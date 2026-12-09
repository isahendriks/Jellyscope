#%%### PACKAGES ###
"""
Fine-tunes DINOv2 (with the convolutional stem from dinov2_model.py) on several tasks at once, so the embedding
becomes better for BOTH the debris filter and the classifier:

    debris head        organism vs debris (the debris filter: lenient threshold, so few organisms are lost)
    group head         taxonomic group (TAXONOMY groups such as Copepoda / Fish / Ctenophora / Snails, and every
                       other tag as a group of its own), trained on every crop tagged at species OR group level,
                       + a DEBRIS_GROUP class for the debris that looks like organisms (debris that gets past the filter
                       is then classified as debris instead of as some organism; its species = the 'debris - x' tags)
    species head       the species WITHIN a group (softmax over the species of one group only), trained only on
                       crops tagged at species level. Prediction: group first, then the species if
                       p(species | group) >= SPECIES_MIN_CONFIDENCE, otherwise the group ('not identified further').
    contrastive loss   on a projection of the embedding: same tag together, different tags apart -- also the rare tags
                       that have no class (Penilia, beroe, tbd - hydrozoa), so they still form clusters

Size input (SIZE_INPUT): the segmented object area from the crop file name (as on the Jetson), not the crop box.

Run ft2: only labelled MONITORING crops, no lab training crops (the 'training' source of the v1 dataset is left out).
Labels come from two FiftyOne datasets, merged per crop (on the raw crop file, so a crop in both is used once):
    V1_DATASET    tags Observation / Debris (/ Unclear, test): organism / debris only
    FT1_DATASET   species tags from labelling the crops the ft1 debris filter kept:
                    tags starting with 'debris'   -> debris
                    'tbd'                         -> crop left out completely
                    'tbd - X'                     -> organism + contrastive only (waits for a taxonomist)
                    PARENT_TAGS (copepod, ...)    -> group level only
                    any other tag                 -> organism + group (+ species if in TAXONOMY)
                  Where both datasets label a crop, the ft1 tag wins (newer and more specific).
The labels are cleaned in the 'CLEAN THE LABELS' cell (ignored / conflicting tags, FT1_RENAME_TAGS merges, missing
files, classes with too few crops); every step prints how many crops it changes.

Start model (START_FROM): the original DINOv2, or an own fine-tuned model (START_MODEL, e.g. ft1) to continue from.
Crops that start model was trained / validated on are never put in the test set.

Splits (fixed, so runs can be compared). Group = the crop's track (same animal in consecutive frames, looked up in the
whole ft1 dataset), or the recording minute for crops without a track; a group is always completely in one split.
    test         crops tagged 'test' in FiftyOne (the debris-filter test set, never trained on)
                 + SPECIES_TEST_PERCENT of the ft1-labelled crops (stable hash of the group), + the rest of their groups
    validation   random groups, stratified by class, ~VAL_PERCENT of all crops
    training     the rest

Training: first EPOCHS_FROZEN epochs with the backbone frozen (only stem + heads), then the last N_BLOCKS blocks
are unfrozen with layer-wise learning-rate decay, warmup + cosine schedule. The best epoch and early stopping use a
validation score (group macro F1 + species macro F1 + debris AP), not the validation loss: once the backbone is unfrozen the model gets
overconfident, so the loss rises while the F1 keeps improving. Label smoothing on the species loss damps that.

At the end, the crops of the FiftyOne dataset are embedded with the fine-tuned model and saved in the same format as
build_fiftyone_dataset.py, so train_debris_filter.py can be run on them (set EMBEDDINGS_PATH there) and compared with
round 4 before all 3.3 million monitoring crops are re-embedded (embed_monitoring.py, FINETUNED_MODEL).
"""
import os
import re
import sys
import copy
import time
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import fiftyone as fo
from fiftyone import ViewField as F
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, accuracy_score, precision_score,
                             recall_score, roc_auc_score, average_precision_score, roc_curve, auc,
                             precision_recall_curve, ConfusionMatrixDisplay)

sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis")
from Manuscript_Analysis.functions.dinov2_model import (DinoV2MultiTask, CropDataset, make_transform, to_displayable, save_model, load_model,
                          hash_percent, object_areas, within_group_log_softmax, hierarchical_predict, ThreadedLoader,
                          MODEL_NAME)

#%%### SETTINGS ###
RUN_NAME = "ft2"                   # name of this fine-tuning run (model file, plots, embeddings folder) -- never overwrites ft1/ft2
MODEL_PATH = r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis\finetuned_models"   # model + plots
EMBEDDINGS_PATH = rf"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\embeddings_dinov2_vitb14_reg_{RUN_NAME}"
V1_DATASET = "jellyscope_debris_filter_v1"       # Observation / Debris tags (its lab 'training' crops are NOT used)
FT1_DATASET = "jellyscope_debris_filter_ft1"     # species tags
DATASET_NAME = V1_DATASET                        # the dataset embedded at the end (for train_debris_filter.py)

### Labels (cleaned in the 'CLEAN THE LABELS' cell)
ORGANISM_TAG, DEBRIS_TAG = "Observation", "Debris"   # v1
IGNORE_TAGS = ["Unclear"]                            # v1: no organism/debris label
TEST_TAG = "test"                                    # both datasets: always in the test set
FT1_DEBRIS_PREFIX = "debris"                         # ft1: tags starting with this (any case) are debris
FT1_TBD_PREFIX = "tbd"                               # ft1: 'tbd' = unknown -> crop left out completely;
                                                     #      'tbd - X' = still to be checked by a taxonomist -> no group /
                                                     #      species label (organism label and contrastive loss only)
FT1_RENAME_TAGS = {                                  # ft1: merge tags into one class: {'old tag': 'new class'}
    # 'mnemiopsis larvae': 'mnemiopsis',
}

### Taxonomy (hierarchical heads). Group head: every group; species head: the species WITHIN a group.
### TAXONOMY: group -> its species tags. PARENT_TAGS: tag -> group, for crops identified only to the group.
### A tag in neither is a group of its own (shrimp, Luidia, amphipod, ...).
TAXONOMY = {
    "Copepoda":   ["calanus", "centropages"],
    "Fish":       ["Labriidae", "gobiidae"],
    "Ctenophora": ["mnemiopsis", "mnemiopsis larvae", "pleurobrachia", "beroe"],
    "Snails":     ["snail_single", "snail_double"],
    "Oikopleura": ["oikopleura - full", "oikopleura - house"],
}
PARENT_TAGS = {"copepod": "Copepoda", "fish": "Fish", "ctenophore": "Ctenophora"}
### Debris as a class of the group head: crops that get past the debris filter but are debris are then classified as
### debris instead of being forced into an organism group. Its 'species' are the specific ft1 debris tags
### ('debris - filament', ...); DEBRIS_GROUP_ONLY_TAGS get the group label only.
### apply_debris_filter.py then keeps a crop only if p_organism > threshold AND the predicted group is not DEBRIS_GROUP.
DEBRIS_GROUP = "Debris"            # None = debris not in the group head (as ft2 and older)
DEBRIS_GROUP_ONLY_TAGS = ["debris", "debris - tbd"]
DEBRIS_GROUP_V1 = "passed_ft1_filter"   # which v1 'Debris' crops (no ft1 debris tag) also get the Debris group label:
                                   #   "passed_ft1_filter" = only those in the ft1 dataset (kept by the ft1 debris filter, so
                                   #                         hard cases that look like organisms) -- the easy debris is left
                                   #                         to the debris head, so it doesn't swamp the Debris class
                                   #   "all" = every v1 debris crop,  "none" = only crops with an ft1 debris tag
MIN_GROUP_SAMPLES = 40             # groups with fewer crops: no group label (organism + contrastive loss only)
MIN_SPECIES_SAMPLES = 40           # species with fewer crops: group label only (e.g. beroe -> Ctenophora)
SPECIES_MIN_CONFIDENCE = 0.5       # prediction: report the species only if p(species | group) >= this, else the group

### Size input of the model
SIZE_INPUT = "object_area"         # "object_area" = segmented area of the organism from the file name (as on the Jetson)
                                   # "box"         = crop box area (width * height * 0.02^2), as ft1 and older

### Splits
### Group = the track of the crop (same animal in consecutive frames), or for crops without a track (the debris
### filter's rejected crops have none) the recording minute. A group is always completely in one split.
SPECIES_TEST_PERCENT = 15          # share of the ft1-labelled crops (per group) held out for the species test
VAL_PERCENT = 15                   # validation: random groups, stratified by class, this share of all crops

### Model to start from
START_FROM = "original"            # "finetuned" = continue from an own fine-tuned model (START_MODEL),
                                   # "original"  = pretrained DINOv2 from torch hub
START_MODEL = os.path.join(MODEL_PATH, "dinov2_multitask_ft1.pth")
USE_STEM = True                    # only for START_FROM = "original" (a fine-tuned model brings its own stem setting):
STEM_CHANNELS = 32                 # convolutional stem in front of DINOv2 (starts as "do nothing", see dinov2_model.py)
HEAD_HIDDEN = 256
HEAD_DROPOUT = 0.2

### Training
EPOCHS_FROZEN = 3                  # phase 1: backbone frozen, only stem + heads learn (so they don't wreck the backbone)
EPOCHS_UNFROZEN = 30               # phase 2 (maximum): last N_BLOCKS blocks unfrozen; early stopping usually ends sooner
N_BLOCKS = 6                       # transformer blocks to unfreeze (of 12)
BATCH_SIZE = 64
LR_HEADS = 1e-3                    # heads + size encoder
LR_STEM = 1e-4
LR_BACKBONE = 1e-5                 # last block; earlier blocks get LR_BACKBONE * LAYER_DECAY^n
LAYER_DECAY = 0.8
WEIGHT_DECAY = 0.05
WARMUP_EPOCHS = 1                  # linear warmup at the start of phase 2, then cosine decay
PATIENCE = 5                       # phase 2: stop when the validation score has not improved for this many epochs
SPECIES_LOSS_WEIGHT = 1.0          # total loss = debris + GROUP_LOSS_WEIGHT * group + SPECIES_LOSS_WEIGHT * species
GROUP_LOSS_WEIGHT = 1.0            #              + CONTRASTIVE_WEIGHT * contrastive
LABEL_SMOOTHING = 0.1              # group / species cross-entropy; keeps the model from getting overconfident (0 = off)
DEBRIS_AP_WEIGHT = 1.0             # validation score = group macro F1 + species macro F1 + DEBRIS_AP_WEIGHT * debris AP
                                   # (the F1s averaged over the ORGANISM groups / species only, so the large Debris class
                                   # can't hide a worse taxonomy; debris predicted as an organism group still lowers
                                   # that group's precision, so rejecting debris is rewarded)

### Contrastive loss (supervised contrastive, on a projection of the embedding): crops with the same ft1 tag are pulled
### together, different tags pushed apart -- also the rare tags without a class (Penilia, beroe, tbd - hydrozoa, ...),
### so they still form their own clusters in the latent space. A parent tag (copepod) is neither pulled to nor pushed
### from its own species (calanus). A memory queue of earlier batches gives rare tags positives in almost every step.
CONTRASTIVE_WEIGHT = 0.5           # 0 = off
CONTRASTIVE_TEMPERATURE = 0.1
CONTRASTIVE_QUEUE = 4096           # projections remembered from earlier batches
PROJ_DIM = 128
CONTRAST_EXCLUDE_TAGS = ["debris", "debris - tbd"]   # too mixed to be one cluster (the specific debris tags are used)
NUM_WORKERS = 16                   # THREADS loading crops (not processes, so it also works in Jupyter); 0 = main thread
                                   # (this PC: 24 cores / 32 threads; above ~16 the GIL limits the gain)
USE_AMP = True                     # bf16 mixed precision on the GPU (faster, less memory)
SEED = 0

MAX_MISSED_ORGANISMS = 0.05        # for the debris test report: threshold tuned on the validation crops to miss at most this share
EMBED_DATASET = True               # at the end: embed all FiftyOne crops with the fine-tuned model

os.makedirs(MODEL_PATH, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

### The model to start from: its stem setting decides the image transform
if START_FROM == "finetuned":
    start_saved = torch.load(START_MODEL, map_location="cpu", weights_only=False)
    USE_STEM, STEM_CHANNELS = start_saved["config"]["use_stem"], start_saved["config"]["stem_channels"]
    start_model_name = start_saved["config"]["model_name"]
    print(f"Starting from the fine-tuned model {START_MODEL} (stem: {USE_STEM})")
elif START_FROM == "original":
    start_saved, start_model_name = None, MODEL_NAME
    print(f"Starting from the original {MODEL_NAME} (stem: {USE_STEM})")
else:
    raise ValueError(f"START_FROM must be 'finetuned' or 'original', not '{START_FROM}'")

#%%### FUNCTIONS ###

IN_NOTEBOOK = "ipykernel" in sys.modules           # Jupyter / VS Code Interactive Window vs. `python finetune_dinov2.py`

def show():
    """plt.show() that does not stop the script when it runs in a terminal: the figure window opens and the script
    goes on (the window only redraws when the script draws the next figure). At the end of the script all windows
    stay open until you close them. In Jupyter it is the normal plt.show()."""
    if IN_NOTEBOOK:
        plt.show()
    else:
        plt.show(block=False)
        plt.pause(0.1)

def make_loader(index, augment, shuffle):
    dataset = CropDataset(filepaths[index], size_mm2[index], species[index], organism[index],
                          transform=make_transform(USE_STEM), augment=augment)
    return ThreadedLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_threads=NUM_WORKERS)

def species_loss_within_group(species_logits, species_target):
    """Cross-entropy of p(species | true group): softmax only over the species of the crop's own group, label
    smoothing only over those species, class-weighted. (A calanus is never compared with a gobiidae here: that is
    the group head's job.)"""
    allowed = species_group_t[None, :] == species_group_t[species_target][:, None]
    log_p = within_group_log_softmax(species_logits, allowed).masked_fill(~allowed, 0.0)
    target = allowed.float() * (LABEL_SMOOTHING / allowed.sum(1, keepdim=True).float())
    target[torch.arange(len(species_target), device=species_target.device), species_target] += 1 - LABEL_SMOOTHING
    weight = species_weights[species_target]
    return (weight * -(target * log_p).sum(1)).sum() / weight.sum()

def losses(out, species_target, organism_target, group_target):
    """Debris loss over the crops with an organism/debris label, group loss over the crops with a group, species loss
    (within the group) over the crops with a species."""
    zero = out["organism"].sum() * 0
    has_o, has_g, has_s = organism_target >= 0, group_target >= 0, species_target >= 0
    return dict(
        debris=debris_loss_fn(out["organism"][has_o], organism_target[has_o].float()) if has_o.any() else zero,
        group=group_loss_fn(out["group"][has_g], group_target[has_g]) if has_g.any() else zero,
        species=species_loss_within_group(out["species"][has_s], species_target[has_s]) if has_s.any() else zero)

def total_loss(parts):
    return (parts["debris"] + GROUP_LOSS_WEIGHT * parts["group"] + SPECIES_LOSS_WEIGHT * parts["species"]
            + CONTRASTIVE_WEIGHT * parts.get("contrastive", 0.0))

class ContrastiveQueue:
    """The projections (and contrastive labels) of the last `size` labelled training crops."""
    def __init__(self, size):
        self.size, self.z, self.tag, self.grp, self.parent = size, None, None, None, None

    def add(self, z, tag, grp, parent):
        if self.z is None:
            self.z, self.tag, self.grp, self.parent = z, tag, grp, parent
        else:
            self.z, self.tag, self.grp, self.parent = (torch.cat([old, new])[-self.size:] for old, new in
                                                       [(self.z, z), (self.tag, tag), (self.grp, grp), (self.parent, parent)])

def contrastive_loss(z, tag, grp, parent, queue):
    """Supervised contrastive loss (Khosla et al. 2020) of the crops in the batch with a contrastive tag, against the
    batch + the queue. Positives: same tag. Ignored (neither positive nor negative): a parent tag vs. a crop of its
    own group (copepod vs. calanus). Everything else is a negative. Then the batch is added to the queue."""
    keep = tag >= 0
    z, tag, grp, parent = z[keep].float(), tag[keep], grp[keep], parent[keep]
    if len(z) == 0:
        return None
    if queue.z is not None:
        bank_z, bank_tag, bank_grp, bank_parent = (torch.cat([a, b]) for a, b in
                                                   [(z, queue.z), (tag, queue.tag), (grp, queue.grp), (parent, queue.parent)])
    else:
        bank_z, bank_tag, bank_grp, bank_parent = z, tag, grp, parent
    logits = z @ bank_z.T / CONTRASTIVE_TEMPERATURE
    not_self = torch.ones_like(logits, dtype=torch.bool)
    not_self[:, :len(z)].fill_diagonal_(False)
    same = tag[:, None] == bank_tag[None, :]
    ignore = (grp[:, None] == bank_grp[None, :]) & (parent[:, None] | bank_parent[None, :]) & ~same
    valid = not_self & ~ignore
    positive = same & valid
    rows = positive.any(dim=1)
    loss = None
    if rows.any():
        row_logits = logits[rows].masked_fill(~valid[rows], float("-inf"))
        log_prob = row_logits - torch.logsumexp(row_logits, dim=1, keepdim=True)
        pos = positive[rows]
        loss = -(log_prob.masked_fill(~pos, 0.0).sum(1) / pos.sum(1)).mean()
    queue.add(z.detach(), tag, grp, parent)
    return loss

def targets(dataset_index, positions):
    """Labels of a batch: CropDataset returns positions within its loader; dataset_index maps them to rows of `labels`."""
    rows = torch.as_tensor(dataset_index, device=device)[positions.to(device)]
    return dict(group=group_t[rows], contrast=contrast_t[rows], contrast_grp=contrast_grp_t[rows], contrast_parent=contrast_parent_t[rows])

@torch.no_grad()
def predict(loader, return_embeddings=False):
    """Runs the model over a loader. Returns dataset positions, species / group logits, organism logit, p_organism
    (and embeddings)."""
    model.eval()
    out = {"index": [], "species_logits": [], "group_logits": [], "organism_logit": [], "p_organism": [], "embeddings": []}
    for images, sizes, _, _, index in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP and device.type == "cuda"):
            embedding = model.embedder(images.to(device, non_blocking=True))
            heads = model.forward_all(embedding, sizes.to(device))
        out["index"].append(index.numpy())
        out["species_logits"].append(heads["species"].float().cpu().numpy())
        out["group_logits"].append(heads["group"].float().cpu().numpy())
        out["organism_logit"].append(heads["organism"].float().cpu().numpy())
        out["p_organism"].append(torch.sigmoid(heads["organism"].float()).cpu().numpy())
        if return_embeddings:
            out["embeddings"].append(embedding.float().cpu().numpy())
    return {k: np.concatenate(v) if v else None for k, v in out.items()}

def species_within_true_group(species_logits, species_target):
    """Predicted species given the TRUE group (what the species head alone gets right)."""
    allowed = species_group[None, :] == species_group[species_target][:, None]
    return np.where(allowed, species_logits, -np.inf).argmax(1)

def evaluate(loader):
    """One pass over the validation crops: losses, debris AUC / AP, group macro F1 and species macro F1 (within the true
    group) averaged over the ORGANISM classes only, and the F1 of the Debris group (NaN without DEBRIS_GROUP)."""
    pred = predict(loader)
    rows = loader.dataset_index[pred["index"]]
    o, g, s = organism[rows], group[rows], species[rows]
    t = lambda a: torch.as_tensor(a, device=device)
    with torch.no_grad():
        parts = losses(dict(species=t(pred["species_logits"]), group=t(pred["group_logits"]), organism=t(pred["organism_logit"])),
                       t(s), t(o), t(g))
    has_o, has_g, has_s = o >= 0, g >= 0, s >= 0
    p = pred["p_organism"]
    group_pred = pred["group_logits"][has_g].argmax(1)
    return dict(debris_loss=parts["debris"].item(), group_loss=parts["group"].item(), species_loss=parts["species"].item(),
                loss=total_loss(parts).item(),
                debris_auc=roc_auc_score(o[has_o], p[has_o]), debris_ap=average_precision_score(o[has_o], p[has_o]),
                group_f1=f1_score(g[has_g], group_pred, labels=organism_groups, average="macro", zero_division=0),
                species_f1=f1_score(s[has_s], species_within_true_group(pred["species_logits"][has_s], s[has_s]),
                                    labels=organism_species, average="macro", zero_division=0),
                debris_group_f1=(f1_score(g[has_g] == debris_group_index, group_pred == debris_group_index, zero_division=0)
                                 if debris_group_index >= 0 else float("nan")))

def selection_score(val):
    """Score for the best epoch / early stopping (higher is better). The F1s are over the organism classes only."""
    return val["group_f1"] + val["species_f1"] + DEBRIS_AP_WEIGHT * val["debris_ap"]

#%%### LOAD THE LABELS FROM FIFTYONE ###

### One record per crop, keyed on the raw crop file (v1 'filepath' = ft1 'original_filepath'), so a crop that is
### labelled in both datasets is used once. Only crops with at least one tag; v1 lab 'training' crops left out.
crops = {}

v1_view = fo.load_dataset(V1_DATASET).match((F("source") != "training") & (F("tags").length() > 0))
for sample_id, path, size, d, t in zip(*v1_view.values(["id", "filepath", "size_mm2", "day", "tags"])):
    crops[path] = dict(filepath=path, raw_filepath=path, size_mm2=size, day=d, track=None, v1_id=sample_id, v1_tags=t,
                       ft1_id=None, ft1_tags=[])

ft1_dataset = fo.load_dataset(FT1_DATASET)
ft1_view = ft1_dataset.match(F("tags").length() > 0)
for sample_id, path, raw_path, size, d, track, t in zip(*ft1_view.values(
        ["id", "filepath", "original_filepath", "size_mm2", "day", "track_id", "tags"])):
    crop = crops.setdefault(raw_path, dict(filepath=path, raw_filepath=raw_path, size_mm2=size, day=d, v1_id=None, v1_tags=[]))
    crop.update(track=track, ft1_id=sample_id, ft1_tags=t)

labels_raw = pd.DataFrame(list(crops.values()))
labels_raw["v1_tags"] = labels_raw["v1_tags"].apply(list)
labels_raw["ft1_tags"] = labels_raw["ft1_tags"].apply(list)

### Track of every crop, also of v1 crops that are untagged in ft1: looked up in the whole ft1 dataset (all crops the
### ft1 debris filter kept). Crops the filter rejected have no track.
track_of_raw = dict(zip(ft1_dataset.values("original_filepath"), ft1_dataset.values("track_id")))
labels_raw["track"] = labels_raw["raw_filepath"].map(track_of_raw)
### Overview of the tagged crops
in_v1, in_ft1 = labels_raw["v1_id"].notna(), labels_raw["ft1_id"].notna()
overview = pd.DataFrame({"crops": [int(in_v1.sum()), int(in_ft1.sum()), int((in_v1 & in_ft1).sum()), len(labels_raw),
                                   int(labels_raw["track"].notna().sum())]},
                        index=[f"tagged in {V1_DATASET} (monitoring crops)", f"tagged in {FT1_DATASET}",
                               "tagged in both (used once)", "tagged crops in total", "  of which with a known track"])
print(overview.to_string(), "\n")

### Every tag, with how the 'CLEAN THE LABELS' cell uses it (before the minimum-crop rules)
def tag_use(column, tag):
    if tag == TEST_TAG:
        return "test set"
    if column == "v1_tags":
        v1_debris = "debris" + {"passed_ft1_filter": f" (+ group {DEBRIS_GROUP} if the ft1 filter kept it)",
                                "all": f", group {DEBRIS_GROUP}"}.get(DEBRIS_GROUP_V1, "") if DEBRIS_GROUP else "debris"
        return {ORGANISM_TAG: "organism", DEBRIS_TAG: v1_debris}.get(tag, "no organism/debris label" if tag in IGNORE_TAGS else "not used")
    renamed = FT1_RENAME_TAGS.get(tag, tag)
    prefix = f"renamed to '{renamed}': " if renamed != tag else ""
    taxonomy_group = {s: g for g, members in TAXONOMY.items() for s in members}
    if renamed.strip().lower() == FT1_TBD_PREFIX:
        return "crop left out (unknown)"
    if renamed.lower().startswith(FT1_DEBRIS_PREFIX):
        if not DEBRIS_GROUP:
            return prefix + "debris"
        return prefix + f"debris, group {DEBRIS_GROUP}" + ("" if renamed in DEBRIS_GROUP_ONLY_TAGS else ", species (debris type)")
    if renamed.lower().startswith(FT1_TBD_PREFIX):
        return prefix + "organism only, no group (waits for a taxonomist)"
    if renamed in PARENT_TAGS:
        return prefix + f"organism, group {PARENT_TAGS[renamed]} (group level only)"
    if renamed in taxonomy_group:
        return prefix + f"organism, group {taxonomy_group[renamed]}, species"
    return prefix + "organism, own group"

def in_contrastive(column, tag):
    renamed = FT1_RENAME_TAGS.get(tag, tag)
    return ("yes" if column == "ft1_tags" and tag != TEST_TAG and renamed not in CONTRAST_EXCLUDE_TAGS
            and renamed.strip().lower() != FT1_TBD_PREFIX else "")

tag_table = pd.DataFrame([dict(dataset=dataset, tag=tag, crops=int(n), use=tag_use(column, tag), contrastive=in_contrastive(column, tag))
                          for dataset, column in [(V1_DATASET, "v1_tags"), (FT1_DATASET, "ft1_tags")]
                          for tag, n in labels_raw[column].explode().dropna().value_counts().items()])
tag_table["use"] = tag_table["use"].str.ljust(tag_table["use"].str.len().max())        # left-aligned text
with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 80):
    print(tag_table.set_index(["dataset", "tag"]).to_string())
print("(min. crops per group / species are applied in the next cell)")

#%%### CLEAN THE LABELS ###
### Every step prints how many crops it changes. The result is `labels`: one row per crop with
###     organism   1 = organism, 0 = debris, -1 = no organism/debris label
###     species    the species class, None = no species label (crop only used for the debris head)
### Organism / debris: the ft1 tag where there is one, otherwise the v1 tag.

labels = labels_raw.copy()
removed = {}

def drop(mask, reason):
    """Removes the rows where mask is True and remembers how many for the summary."""
    global labels
    removed[reason] = int(mask.sum())
    labels = labels[~mask].reset_index(drop=True)
    print(f"  {reason:<60}{removed[reason]:>6} crops removed, {len(labels)} left")

print(f"Cleaning {len(labels)} tagged crops:")

### 1. The test tag only marks the split
labels["is_test_tag"] = labels["v1_tags"].apply(lambda t: TEST_TAG in t) | labels["ft1_tags"].apply(lambda t: TEST_TAG in t)
labels["v1_tags"] = labels["v1_tags"].apply(lambda t: [x for x in t if x != TEST_TAG])
labels["ft1_tags"] = labels["ft1_tags"].apply(lambda t: [x for x in t if x != TEST_TAG])

### 2. 'tbd' (unknown): left out completely. 'tbd - X' (still to be checked) stays, but gets no group / species
drop(labels["ft1_tags"].apply(lambda t: any(x.strip().lower() == FT1_TBD_PREFIX for x in t)), f"ft1 tag '{FT1_TBD_PREFIX}' (unknown)")
is_tbd_tag = lambda x: x.lower().startswith(FT1_TBD_PREFIX)

### 3. ft1 tags: debris / organism tags (renamed / merged with FT1_RENAME_TAGS)
is_debris_tag = lambda x: x.lower().startswith(FT1_DEBRIS_PREFIX)
labels["ft1_debris"] = labels["ft1_tags"].apply(lambda t: any(map(is_debris_tag, t)))
labels["ft1_organism_tags"] = labels["ft1_tags"].apply(lambda t: sorted({FT1_RENAME_TAGS.get(x, x) for x in t if not is_debris_tag(x)}))
conflict = labels["ft1_debris"] & (labels["ft1_organism_tags"].apply(len) > 0)
print(f"  {'ft1 debris and organism tag together -> v1 tag used':<60}{conflict.sum():>6} crops")

def v1_organism(tags_):
    """1 / 0 / -1 from the Observation / Debris tags (both or Unclear -> -1)."""
    if any(tag in tags_ for tag in IGNORE_TAGS) or (ORGANISM_TAG in tags_) == (DEBRIS_TAG in tags_):
        return -1
    return 1 if ORGANISM_TAG in tags_ else 0

ft1_organism = np.where(conflict, -1, np.where(labels["ft1_debris"], 0, np.where(labels["ft1_organism_tags"].apply(len) > 0, 1, -1)))
v1_org = labels["v1_tags"].apply(v1_organism).to_numpy()
labels["organism"] = np.where(ft1_organism >= 0, ft1_organism, v1_org)
disagree = (ft1_organism >= 0) & (v1_org >= 0) & (ft1_organism != v1_org)
print(f"  {'v1 and ft1 disagree on organism/debris -> ft1 tag used':<60}{disagree.sum():>6} crops")

### 4. The organism tag of a crop: only crops with exactly one organism tag (and not a debris tag)
n_tags = labels["ft1_organism_tags"].apply(len)
multi = (n_tags > 1) & ~conflict
if multi.any():
    print("  Tag combinations on one crop:", labels.loc[multi, "ft1_organism_tags"].apply(tuple).value_counts().to_dict())
print(f"  {'more than one organism tag -> organism only, no class':<60}{multi.sum():>6} crops")
labels["tag"] = np.where((n_tags == 1) & ~conflict, labels["ft1_organism_tags"].str[0], None)

### 5. Crop file missing on disk, size unknown. Size = what the model gets (SIZE_INPUT)
if SIZE_INPUT == "object_area":
    labels["size_mm2"] = object_areas(labels["raw_filepath"])
elif SIZE_INPUT != "box":
    raise ValueError(f"SIZE_INPUT must be 'object_area' or 'box', not '{SIZE_INPUT}'")
drop(~labels["filepath"].apply(os.path.exists), "crop file missing")
drop(~(labels["size_mm2"].astype(float) > 0), f"no size ({SIZE_INPUT})")

### 6. Taxonomy: group and species of every organism tag ('tbd - X' tags: none)
### Debris group: its 'species' are the specific ft1 debris tags (added to TAXONOMY here, so they are saved with the model)
labels["ft1_debris_tags"] = labels["ft1_tags"].apply(lambda t: sorted({FT1_RENAME_TAGS.get(x, x) for x in t if is_debris_tag(x)}))
if DEBRIS_GROUP:
    TAXONOMY[DEBRIS_GROUP] = sorted({x for t in labels["ft1_debris_tags"] for x in t} - set(DEBRIS_GROUP_ONLY_TAGS), key=str.lower)
species_to_group = {s: g for g, members in TAXONOMY.items() for s in members}
def group_of_tag(tag):
    if not isinstance(tag, str) or is_tbd_tag(tag):
        return None
    return PARENT_TAGS.get(tag) or species_to_group.get(tag) or tag
labels["group"] = labels["tag"].apply(group_of_tag)
labels["species"] = labels["tag"].apply(lambda t: t if isinstance(t, str) and t in species_to_group else None)
### Crops with several tags of the SAME group (e.g. oikopleura - full + oikopleura house): group label, no species
multi_tags = (labels["ft1_organism_tags"].apply(len) > 1) & ~labels["ft1_debris"]
groups_of_tags = labels["ft1_organism_tags"].apply(lambda t: {group_of_tag(x) for x in t})
same_group = multi_tags & groups_of_tags.apply(lambda g: len(g) == 1 and None not in g)
labels.loc[same_group, "group"] = groups_of_tags[same_group].apply(lambda g: next(iter(g)))
print(f"  {'several tags of the same group -> group label only':<60}{same_group.sum():>6} crops")

### Debris crops -> the Debris group: every crop with an ft1 debris tag (the ft1 filter kept them, so they look like
### organisms), and v1 debris crops as set by DEBRIS_GROUP_V1. Species = the debris tag if it has exactly one specific one.
if DEBRIS_GROUP:
    passed_ft1 = labels["raw_filepath"].isin(set(track_of_raw)).to_numpy()   # in the ft1 dataset = kept by the ft1 filter
    ft1_conflict = (labels["ft1_debris"] & (labels["ft1_organism_tags"].apply(len) > 0)).to_numpy()   # (rows changed since step 3)
    from_ft1_tag = labels["ft1_debris"].to_numpy() & ~ft1_conflict
    v1_rule = {"passed_ft1_filter": passed_ft1, "all": np.ones(len(labels), dtype=bool),
               "none": np.zeros(len(labels), dtype=bool)}[DEBRIS_GROUP_V1]
    to_debris_group = (labels["organism"].to_numpy() == 0) & ~ft1_conflict & (from_ft1_tag | v1_rule)
    debris_type = labels["ft1_debris_tags"].apply(lambda t: t[0] if len(t) == 1 and t[0] in species_to_group else None)
    labels.loc[to_debris_group, "group"] = DEBRIS_GROUP
    labels.loc[to_debris_group, "species"] = debris_type[to_debris_group]
    n_debris = int((labels["organism"] == 0).sum())
    print(f"  {f'debris -> group {DEBRIS_GROUP}':<60}{to_debris_group.sum():>6} of {n_debris} debris crops "
          f"({(to_debris_group & from_ft1_tag).sum()} ft1 debris tag, {(to_debris_group & ~from_ft1_tag).sum()} v1 '{DEBRIS_TAG}' "
          f"[{DEBRIS_GROUP_V1}]; the rest train only the debris head), {debris_type[to_debris_group].notna().sum()} with a debris type")
print(f"  {'tbd - X: no group / species (organism + contrastive only)':<60}"
      f"{labels['tag'].apply(lambda t: isinstance(t, str) and is_tbd_tag(t)).sum():>6} crops")

### 7. Too few crops: groups -> no group label; species -> group label only; a group needs >= 2 species for a species head
group_counts = labels["group"].value_counts()
small_groups = group_counts[group_counts < MIN_GROUP_SAMPLES]
labels.loc[labels["group"].isin(small_groups.index), ["group", "species"]] = None
print(f"  {f'groups with < {MIN_GROUP_SAMPLES} crops -> no group label':<60}{small_groups.sum():>6} crops: {small_groups.to_dict()}")
species_counts_all = labels["species"].value_counts()
small_species = species_counts_all[species_counts_all < MIN_SPECIES_SAMPLES]
labels.loc[labels["species"].isin(small_species.index), "species"] = None
print(f"  {f'species with < {MIN_SPECIES_SAMPLES} crops -> group label only':<60}{small_species.sum():>6} crops: {small_species.to_dict()}")
species_per_group = labels.dropna(subset=["species"]).groupby("group")["species"].nunique()
single = species_per_group[species_per_group < 2].index
if len(single):
    print(f"  groups with < 2 species classes left -> group label only: {list(single)}")
    labels.loc[labels["group"].isin(single), "species"] = None

### 8. Contrastive tag: the ft1 tag (also rare / 'tbd - X' / debris types), except the mixed CONTRAST_EXCLUDE_TAGS.
### contrast_group / contrast_parent: a parent tag ('copepod', 'tbd - ctenophore') is not pushed away from its species.
def ft1_single_tag(tags_):
    tags_ = sorted({FT1_RENAME_TAGS.get(x, x) for x in tags_})
    return tags_[0] if len(tags_) == 1 and tags_[0] not in CONTRAST_EXCLUDE_TAGS else None
labels["contrast_tag"] = labels["ft1_tags"].apply(ft1_single_tag)
group_names_lower = {g.lower(): g for g in set(TAXONOMY) | set(PARENT_TAGS.values())}
def contrast_group(tag):
    """(group, is_parent) of a contrastive tag."""
    if tag in PARENT_TAGS:
        return PARENT_TAGS[tag], True
    if tag in species_to_group:
        return species_to_group[tag], False
    if is_tbd_tag(tag):
        suffix = tag.split("-", 1)[-1].strip()
        target = group_of_tag(suffix) if suffix in PARENT_TAGS or suffix in species_to_group else group_names_lower.get(suffix.lower(), suffix)
        return target, True
    return tag, False
cg = labels["contrast_tag"].apply(lambda t: contrast_group(t) if isinstance(t, str) else (None, False))
labels["contrast_group"], labels["contrast_parent"] = cg.str[0], cg.str[1].astype(bool)

### 9. No label left
drop((labels["organism"] < 0) & labels["group"].isna() & labels["contrast_tag"].isna(), "no organism/debris, group or contrastive label")

### Classes. Group order: groups with species first (as in TAXONOMY), then the others alphabetically
group_classes = [g for g in TAXONOMY if g in set(labels["group"].dropna())]
group_classes += sorted(set(labels["group"].dropna()) - set(group_classes), key=str.lower)
species_classes = [s for g in group_classes for s in TAXONOMY.get(g, []) if s in set(labels["species"].dropna())]
group_to_index = {g: i for i, g in enumerate(group_classes)}
class_to_index = {c: i for i, c in enumerate(species_classes)}
species_group = np.array([group_to_index[species_to_group[s]] for s in species_classes])   # group index of every species
num_groups, num_classes = len(group_classes), len(species_classes)
debris_group_index = group_to_index.get(DEBRIS_GROUP, -1) if DEBRIS_GROUP else -1        # -1 = no Debris group
organism_groups = [i for i in range(num_groups) if i != debris_group_index]                # for the validation score
organism_species = [i for i in range(num_classes) if species_group[i] != debris_group_index]
contrast_classes = sorted(labels["contrast_tag"].dropna().unique(), key=str.lower)
contrast_group_classes = sorted(labels["contrast_group"].dropna().unique(), key=str.lower)

### Arrays used by the rest of the script
organism = labels["organism"].to_numpy(dtype=int)
group = labels["group"].map(group_to_index).fillna(-1).to_numpy(dtype=int)
species = labels["species"].map(class_to_index).fillna(-1).to_numpy(dtype=int)
contrast = labels["contrast_tag"].map({c: i for i, c in enumerate(contrast_classes)}).fillna(-1).to_numpy(dtype=int)
contrast_grp = labels["contrast_group"].map({c: i for i, c in enumerate(contrast_group_classes)}).fillna(-1).to_numpy(dtype=int)
contrast_parent = labels["contrast_parent"].to_numpy(dtype=bool)
ids = np.array([f"ft1:{f}" if pd.notna(f) else f"v1:{v}" for f, v in zip(labels["ft1_id"], labels["v1_id"])])   # 'dataset:sample id'
filepaths = labels["filepath"].to_numpy()
size_mm2 = labels["size_mm2"].to_numpy(dtype=np.float32)       # the model's size input (SIZE_INPUT)
day = labels["day"].to_numpy(dtype=object)
is_ft1_labelled = (labels["ft1_id"].notna() & (labels["ft1_tags"].apply(len) > 0)).to_numpy()
is_test_tag = labels["is_test_tag"].to_numpy()

def split_group(day_, track, raw_path):
    """The track of the crop, otherwise its recording minute (from 'frame_YYYYMMDD_HHMMSS_...'), otherwise the file."""
    if pd.notna(track) and track >= 0:
        return f"{day_}_track{int(track)}"
    minute = re.search(r"frame_(\d{8})_(\d{4})\d{2}_", os.path.basename(raw_path))
    return f"{minute.group(1)}_{minute.group(2)}" if minute else raw_path

split_groups = np.array([split_group(d, t, p) for d, t, p in zip(labels["day"], labels["track"], labels["raw_filepath"])])

print(f"\n{len(labels)} crops (removed {len(labels_raw) - len(labels)} of {len(labels_raw)})")
print(f"  organism/debris labels: {(organism == 1).sum()} organism, {(organism == 0).sum()} debris")
print(f"  group labels:   {(group >= 0).sum()} crops in {num_groups} groups")
print(f"  species labels: {(species >= 0).sum()} crops in {num_classes} species of "
      f"{sorted({species_to_group[s] for s in species_classes})}")
print(f"  contrastive:    {(contrast >= 0).sum()} crops with {len(contrast_classes)} tags")
print("  (per class and split: see the 'TRAINING DATA' cell)")

#%%### SPLITS: test (fixed), validation (grouped), training ###

### Test (fixed, so runs can be compared): crops tagged 'test' + SPECIES_TEST_PERCENT of the ft1-labelled crops
### (stable hash of the group), then extended to their whole group so no animal is in both test and training.
is_ft1_test = is_ft1_labelled & np.array([hash_percent(g) < SPECIES_TEST_PERCENT for g in split_groups])

### Crops the start model was trained / validated on can't be test crops (the model has already seen them), and neither
### can the rest of their group. Its saved ids may be 'dataset:id' or a bare id, so only the id part is compared.
if start_saved is not None:
    start_seen_ids = {str(i).split(":")[-1] for key in ["train_ids", "val_ids"] for i in start_saved.get(key, [])}
    seen_by_start = labels["v1_id"].isin(start_seen_ids).to_numpy() | labels["ft1_id"].isin(start_seen_ids).to_numpy()
    seen_by_start = np.isin(split_groups, split_groups[seen_by_start])
    print(f"Labelled crops (incl. their groups) the start model was trained/validated on: {seen_by_start.sum()}, "
          f"of which {(seen_by_start & (is_test_tag | is_ft1_test)).sum()} would otherwise be test -> training/validation")
else:
    seen_by_start = np.zeros(len(labels), dtype=bool)
is_test_tag_split = is_test_tag & ~seen_by_start
is_ft1_test &= ~seen_by_start
is_test = np.isin(split_groups, split_groups[is_test_tag_split | is_ft1_test]) & ~seen_by_start
print(f"Test: {is_test_tag_split.sum()} tagged '{TEST_TAG}', {is_ft1_test.sum()} ft1-labelled held out, "
      f"{(is_test & ~is_test_tag_split & ~is_ft1_test).sum()} more from the same groups -> {is_test.sum()} crops")
rest = np.where(~is_test)[0]

### Validation: random groups, stratified on the species where there is one, otherwise the taxonomic group, otherwise
### organism / debris. n_splits is chosen so that one fold is about VAL_PERCENT of all crops.
strata = np.where(species[rest] >= 0, species[rest],
                  np.where(group[rest] >= 0, num_classes + group[rest], num_classes + num_groups + organism[rest]))
n_val_splits = max(2, round(len(rest) / (VAL_PERCENT / 100 * len(labels))))
fit_pos, val_pos = next(StratifiedGroupKFold(n_splits=n_val_splits, shuffle=True, random_state=SEED)
                        .split(rest, strata, split_groups[rest]))
train_index, val_index, test_index = rest[fit_pos], rest[val_pos], np.where(is_test)[0]

for name, index in [("train", train_index), ("validation", val_index), ("test", test_index)]:
    print(f"{name:>10}: {len(index):6d} crops ({len(index) / len(labels):.0%}) | organism {np.sum(organism[index] == 1):5d}, "
          f"debris {np.sum(organism[index] == 0):5d}, with species {np.sum(species[index] >= 0):5d} | {len(set(split_groups[index]))} groups")
for (a, ia), (b, ib) in [(("training", train_index), ("validation", val_index)), (("training", train_index), ("test", test_index)),
                         (("validation", val_index), ("test", test_index))]:
    assert not set(split_groups[ia]) & set(split_groups[ib]), f"a group is in both {a} and {b}"
for name, index in [("validation", val_index), ("test", test_index)]:
    missing = ([c for i, c in enumerate(group_classes) if not np.any(group[index] == i)]
               + [c for i, c in enumerate(species_classes) if not np.any(species[index] == i)])
    if missing:
        print(f"WARNING: no {name} crops for {missing}")

train_loader = make_loader(train_index, augment=True, shuffle=True)
val_loader = make_loader(val_index, augment=False, shuffle=False)
test_loader = make_loader(test_index, augment=False, shuffle=False)
for loader, index in [(train_loader, train_index), (val_loader, val_index), (test_loader, test_index)]:
    loader.dataset_index = index     # dataset positions of the loader's crops (CropDataset returns positions within the loader)

#%%### TRAINING DATA: crops per class and split, and example crops as the model gets them ###

### Crops per class and split, for each head
def count_row(mask):
    return [int(np.sum(mask[index])) for index in (train_index, val_index, test_index)] + [int(mask.sum())]

columns = ["train", "validation", "test", "total"]
def table(masks, index):
    t = pd.DataFrame([count_row(m) for m in masks], index=index, columns=columns)
    t.loc["TOTAL"] = t.sum()
    return t

group_table = table([group == i for i in range(num_groups)],
                    [f"{g}  ({', '.join(c for c in TAXONOMY[g] if c in species_classes)} + group level)" if g in TAXONOMY
                     else g for g in group_classes])
species_table = table([species == i for i in range(num_classes)],
                      [f"{group_classes[species_group[i]]} / {s}" for i, s in enumerate(species_classes)])
contrast_table = table([contrast == i for i in range(len(contrast_classes))], contrast_classes)
contrast_only = [c for i, c in enumerate(contrast_classes) if not np.any((contrast == i) & (group >= 0))]
debris_table = pd.DataFrame([count_row((organism == 1) & (group >= 0)), count_row((organism == 1) & (group < 0)),
                             count_row(organism == 1), count_row(organism == 0), count_row(organism >= 0)],
                            index=["organism, with group label", "organism, no group label", "organism (all)", "debris", "TOTAL"],
                            columns=columns)
all_table = pd.DataFrame([count_row(np.ones(len(labels), dtype=bool))], index=["all crops"], columns=columns)

print(f"Size input: {SIZE_INPUT}  (median {np.median(size_mm2):.2f} mm2, 1-99% {np.percentile(size_mm2, 1):.2f} - "
      f"{np.percentile(size_mm2, 99):.1f} mm2)")
print(f"\n=== Group head: {num_groups} groups (crops with one organism tag; groups with >= {MIN_GROUP_SAMPLES} crops) ===")
print(group_table.to_string())
print(f"\n=== Species head: {num_classes} species within {len(set(species_group))} groups "
      f"(species with >= {MIN_SPECIES_SAMPLES} crops; the rest of the group trains only the group head) ===")
print(species_table.to_string())
print("\n=== Debris head: organism vs debris ===")
print(debris_table.to_string())
print(f"\n=== Contrastive loss: {len(contrast_classes)} tags (weight {CONTRASTIVE_WEIGHT}); "
      f"tags in neither the group nor the species head: {contrast_only} ===")
print(contrast_table.to_string())
print("\n=== All crops used (a crop can train several heads) ===")
print(all_table.to_string())
print(f"\nRemoved while cleaning: {removed}")

### Example crops after preprocessing and augmentation, exactly as they enter the training:
### debris, observations, one per group, one per species, one per tag that is only in the contrastive loss
n_cols = 8
example_rng = np.random.default_rng(SEED)
train_dataset = train_loader.dataset             # positions in here = positions in train_index
sections = [("debris", [("debris", organism == 0)] * n_cols),
            ("observations", [("observation", organism == 1)] * n_cols),
            ("groups", [(g, group == i) for i, g in enumerate(group_classes)]),
            ("species", [(s, species == i) for i, s in enumerate(species_classes)]),
            ("contrastive only", [(c, contrast == contrast_classes.index(c)) for c in contrast_only])]
sections = [(name, items) for name, items in sections if items]
n_rows = sum(int(np.ceil(len(items) / n_cols)) for _, items in sections)
fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.9 * n_cols, 2.15 * n_rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")

row = 0
for name, items in sections:
    used = set()
    for k, (title, mask) in enumerate(items):
        candidates = np.setdiff1d(np.where(mask[train_index])[0], list(used))
        if len(candidates) == 0:
            continue
        position = example_rng.choice(candidates)
        used.add(position)
        img, size, _, _, _ = train_dataset[position]
        ax = axes[row + k // n_cols, k % n_cols]
        ax.imshow(to_displayable(img), cmap="gray")
        ax.set_title(f"{title}\n{size:.2f} mm2", fontsize=7)
    axes[row, 0].text(-0.15, 0.5, name, transform=axes[row, 0].transAxes, rotation=90, ha="right", va="center", fontsize=9, fontweight="bold")
    row += int(np.ceil(len(items) / n_cols))
fig.suptitle(f"Training crops as the model gets them ({'grayscale + stem input' if USE_STEM else 'RGB, normalised'}, augmented); "
             f"size = {SIZE_INPUT.replace('_', ' ')}", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_training_examples.png"), dpi=200)   # before show(): after it the figure is empty
show()

#%%### MODEL, LOSSES ###

model = DinoV2MultiTask(num_classes, start_model_name, use_stem=USE_STEM, stem_channels=STEM_CHANNELS,
                        hidden=HEAD_HIDDEN, dropout=HEAD_DROPOUT, pretrained=(START_FROM == "original"),
                        num_groups=num_groups, proj_dim=PROJ_DIM if CONTRASTIVE_WEIGHT > 0 else None)

### Starting from a fine-tuned model: take over its weights (stem + DINOv2, and the size encoder / debris head if
### they have the same shape). The species / group heads only if they have exactly the same classes.
if start_saved is not None:
    own_state = model.state_dict()
    same_species = list(start_saved.get("species_classes", [])) == list(species_classes)
    same_groups = list(start_saved.get("group_classes", [])) == list(group_classes)
    start_state = {k: v for k, v in start_saved["state_dict"].items()
                   if k in own_state and v.shape == own_state[k].shape
                   and (same_species or not k.startswith("species_head.")) and (same_groups or not k.startswith("group_head."))}
    model.load_state_dict(start_state, strict=False)
    new_parts = sorted({k.split(".")[0] for k in own_state if k not in start_state})
    print(f"Loaded {len(start_state)} of {len(own_state)} weights from {START_MODEL}; starting new: {new_parts or 'nothing'}")
model = model.to(device)

### Labels on the GPU (looked up per batch with targets())
group_t, contrast_t = torch.as_tensor(group, device=device), torch.as_tensor(contrast, device=device)
contrast_grp_t, contrast_parent_t = torch.as_tensor(contrast_grp, device=device), torch.as_tensor(contrast_parent, device=device)
species_group_t = torch.as_tensor(species_group, device=device)

### Class balance from the training crops: groups weighted equally, species weighted equally, organisms and debris weighted equally
def class_weights(y, n):
    counts = np.bincount(y[y >= 0], minlength=n).astype(np.float32)
    return torch.tensor(counts.sum() / (n * np.maximum(counts, 1)), device=device)
species_weights = class_weights(species[train_index], num_classes)
group_weights = class_weights(group[train_index], num_groups)
pos_weight = torch.tensor(np.sum(organism[train_index] == 0) / max(np.sum(organism[train_index] == 1), 1), device=device)
group_loss_fn = nn.CrossEntropyLoss(weight=group_weights, label_smoothing=LABEL_SMOOTHING)
debris_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
print(f"Debris pos_weight {pos_weight.item():.2f}")
print(f"Group weights   {dict(zip(group_classes, np.round(group_weights.cpu().numpy(), 2)))}")
print(f"Species weights {dict(zip(species_classes, np.round(species_weights.cpu().numpy(), 2)))}")

def head_param_groups():
    heads = [model.size_encoder, model.species_head, model.debris_head, model.group_head, model.projection]
    groups_ = [dict(params=[p for h in heads if h is not None for p in h.parameters()], lr=LR_HEADS, weight_decay=1e-4, name="heads")]
    if model.embedder.stem is not None:
        groups_.append(dict(params=list(model.embedder.stem.parameters()), lr=LR_STEM, weight_decay=1e-4, name="stem"))
    return groups_

#%%### TRAIN ###

history = {k: [] for k in ["train_loss", "train_contrastive_loss", "val_loss", "val_debris_loss", "val_group_loss",
                           "val_species_loss", "val_debris_auc", "val_debris_ap", "val_group_f1", "val_species_f1",
                           "val_debris_group_f1", "val_score", "phase"]}
queue = ContrastiveQueue(CONTRASTIVE_QUEUE)
best_score, best_val_loss, best_epoch, best_state = -np.inf, None, None, None
epochs_without_improvement = 0
n_epochs = EPOCHS_FROZEN + EPOCHS_UNFROZEN
steps_per_epoch = len(train_loader)
start_time = time.time()

for epoch in range(n_epochs):
    frozen = epoch < EPOCHS_FROZEN

    ### Phase 1: backbone frozen. Phase 2 (first epoch): unfreeze the last N_BLOCKS, new optimizer + schedule
    if epoch == 0:
        model.embedder.freeze_backbone()
        optimizer = torch.optim.AdamW(head_param_groups())
        scheduler = None
        print(f"\nPhase 1: {EPOCHS_FROZEN} epochs with the backbone frozen (stem + heads only)")
    if epoch == EPOCHS_FROZEN:
        model.embedder.unfreeze_last_blocks(N_BLOCKS)
        optimizer = torch.optim.AdamW(head_param_groups() +
                                      model.embedder.backbone_param_groups(LR_BACKBONE, LAYER_DECAY, WEIGHT_DECAY))
        warmup_steps = WARMUP_EPOCHS * steps_per_epoch
        total_steps = EPOCHS_UNFROZEN * steps_per_epoch
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (step + 1) / warmup_steps if step < warmup_steps
                                                      else 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps))))
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\nPhase 2: last {N_BLOCKS} blocks unfrozen ({n_trainable / 1e6:.1f} M trainable parameters)")

    model.train()
    if frozen:
        model.embedder.backbone.eval()
    running_loss, running_contrastive, n_seen, n_contrastive = 0.0, 0.0, 0, 0
    epoch_start = time.time()
    for batch_idx, (images, sizes, species_target, organism_target, positions) in enumerate(train_loader):
        images, sizes = images.to(device, non_blocking=True), sizes.to(device)
        species_target, organism_target = species_target.to(device), organism_target.to(device)
        batch = targets(train_loader.dataset_index, positions)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP and device.type == "cuda"):
            out = model.forward_all(model.embedder(images), sizes)
        out = {k: v.float() if v is not None else None for k, v in out.items()}
        parts = losses(out, species_target, organism_target, batch["group"])
        if out["projection"] is not None:
            contrastive = contrastive_loss(out["projection"], batch["contrast"], batch["contrast_grp"], batch["contrast_parent"], queue)
            if contrastive is not None:
                parts["contrastive"] = contrastive
                running_contrastive += contrastive.item()
                n_contrastive += 1
        loss = total_loss(parts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item() * len(images)
        n_seen += len(images)
        print(f"Epoch {epoch + 1}/{n_epochs} - batch {batch_idx + 1}/{steps_per_epoch} - loss {loss.item():.4f}", end="\r")

    val = evaluate(val_loader)
    history["train_loss"].append(running_loss / n_seen)
    history["train_contrastive_loss"].append(running_contrastive / max(n_contrastive, 1))
    history["phase"].append(1 if frozen else 2)
    for k in ["loss", "debris_loss", "group_loss", "species_loss", "debris_auc", "debris_ap", "group_f1", "species_f1",
              "debris_group_f1"]:
        history[f"val_{k}"].append(val[k])
    score = selection_score(val)
    history["val_score"].append(score)

    epoch_time = time.time() - epoch_start
    print(f"Epoch {epoch + 1}/{n_epochs} (phase {1 if frozen else 2}) - train loss {history['train_loss'][-1]:.4f} "
          f"(contrastive {history['train_contrastive_loss'][-1]:.3f}) | val loss {val['loss']:.4f} (debris {val['debris_loss']:.3f}, "
          f"group {val['group_loss']:.3f}, species {val['species_loss']:.3f}) | val debris AP {val['debris_ap']:.4f} | "
          f"val group F1 {val['group_f1']:.4f}, species F1 {val['species_f1']:.4f} (organism classes)"
          + (f", {DEBRIS_GROUP} group F1 {val['debris_group_f1']:.4f}" if debris_group_index >= 0 else "") + f" | score {score:.4f} | "
          f"{epoch_time / 60:.1f} min/epoch", flush=True)

    ### Keep the best model (highest validation score); early stopping only in phase 2
    if score > best_score:
        best_score, best_val_loss, best_epoch = score, val["loss"], epoch + 1
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
    elif not frozen:
        epochs_without_improvement += 1
        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch + 1}: no improvement in validation score for {PATIENCE} epochs")
            break

model.load_state_dict(best_state)
print(f"Best epoch {best_epoch}, validation score {best_score:.4f} (loss {best_val_loss:.4f}), "
      f"total time {(time.time() - start_time) / 60:.0f} min")

### Plot the training history
epochs_axis = np.arange(1, len(history["train_loss"]) + 1)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].plot(epochs_axis, history["train_loss"], label="train (incl. contrastive)")
axes[0].plot(epochs_axis, history["val_loss"], label="validation (no contrastive)")
axes[0].plot(epochs_axis, history["train_contrastive_loss"], label="train contrastive", linestyle="--")
axes[0].set_ylabel("loss")
axes[1].plot(epochs_axis, history["val_debris_auc"], label="debris ROC AUC")
axes[1].plot(epochs_axis, history["val_debris_ap"], label="debris AP (organism)")
axes[1].set_ylabel("validation")
axes[2].plot(epochs_axis, history["val_group_f1"], label="group macro F1 (organism groups)")
axes[2].plot(epochs_axis, history["val_species_f1"], label="species macro F1 (within group, organisms)")
if debris_group_index >= 0:
    axes[2].plot(epochs_axis, history["val_debris_group_f1"], label=f"{DEBRIS_GROUP} group F1")
axes[2].set_ylabel("validation")
for ax in axes:
    ax.axvline(EPOCHS_FROZEN + 0.5, color="grey", linestyle=":", label="unfreeze")
    ax.axvline(best_epoch, color="grey", linestyle="--", label=f"best epoch ({best_epoch})")
    ax.set_xlabel("epoch"); ax.grid(); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_history.png"), dpi=200)
show()

#%%### SAVE THE MODEL ###

model_file = os.path.join(MODEL_PATH, f"dinov2_multitask_{RUN_NAME}.pth")
if os.path.exists(model_file):
    raise SystemExit(f"{model_file} already exists: set a new RUN_NAME (or delete the file) so no model is overwritten")
save_model(model_file, model, species_classes=species_classes, group_classes=group_classes, species_group=species_group,
           debris_group=DEBRIS_GROUP if debris_group_index >= 0 else None, contrast_classes=contrast_classes, label_datasets=[V1_DATASET, FT1_DATASET], best_epoch=best_epoch,
           best_val_loss=best_val_loss, best_val_score=best_score, history=history, train_ids=ids[train_index], val_ids=ids[val_index],
           test_ids=ids[test_index], settings={k: v for k, v in globals().items() if k.isupper() and not k.startswith("_")})
print(f"Saved the model to {model_file}   (load with dinov2_model.load_model)")

#%%### TEST: groups and species ###

test_pred = predict(test_loader)
val_pred = predict(val_loader)
test_rows = test_index[test_pred["index"]]
test_species, test_organism, test_group = species[test_rows], organism[test_rows], group[test_rows]
hier = hierarchical_predict(torch.tensor(test_pred["group_logits"]), torch.tensor(test_pred["species_logits"]),
                            species_group, group_classes, species_classes, SPECIES_MIN_CONFIDENCE)

### 1. Group head: all test crops with a group label (crops tagged at species level count for their group)
has_group = test_group >= 0
group_predicted = test_pred["group_logits"][has_group].argmax(1)
group_acc = accuracy_score(test_group[has_group], group_predicted)
group_f1 = f1_score(test_group[has_group], group_predicted, average="macro")
print(f"\n=== Group head ({has_group.sum()} test crops): accuracy {group_acc:.4f}, macro F1 {group_f1:.4f}"
      + (f", macro F1 over the organism groups only {f1_score(test_group[has_group], group_predicted, labels=organism_groups, average='macro', zero_division=0):.4f}"
         if debris_group_index >= 0 else "") + " ===")
print(classification_report(test_group[has_group], group_predicted, labels=range(num_groups), target_names=group_classes,
                            digits=3, zero_division=0))

### 2. Species head alone: the species given the TRUE group (test crops with a species label)
has_species = test_species >= 0
species_given_group = species_within_true_group(test_pred["species_logits"][has_species], test_species[has_species])
print(f"=== Species head, given the true group ({has_species.sum()} test crops): accuracy "
      f"{accuracy_score(test_species[has_species], species_given_group):.4f}, macro F1 "
      f"{f1_score(test_species[has_species], species_given_group, average='macro'):.4f} ===")
print(classification_report(test_species[has_species], species_given_group, labels=range(num_classes),
                            target_names=[f"{group_classes[species_group[i]]} / {s}" for i, s in enumerate(species_classes)],
                            digits=3, zero_division=0))

### 3. End to end, as the model is used: the group, then the species within the PREDICTED group if
###    p(species | group) >= SPECIES_MIN_CONFIDENCE, otherwise the group name.
###    True label = the species where it is known, otherwise the group (parent tags, rare species, groups without species).
true_label = np.where(has_species, np.array(species_classes + [""], dtype=object)[test_species],
                      np.array(group_classes + [""], dtype=object)[test_group]).astype(str)
y_true, y_pred = true_label[has_group], hier["label"][has_group]
group_right = hier["group"][has_group] == test_group[has_group]
species_reported = hier["species"][has_group] >= 0
truth_is_species = has_species[has_group]
exact = y_true == y_pred
stayed_at_group = group_right & ~species_reported
end_acc = accuracy_score(y_true, y_pred)
end_f1 = f1_score(y_true, y_pred, average="macro")
print(f"=== End to end ({has_group.sum()} test crops; species reported if p(species | group) >= {SPECIES_MIN_CONFIDENCE}) ===")
print(f"  exact label right: {end_acc:.4f} (macro F1 {end_f1:.4f}),  group right: {group_right.mean():.4f}")
print(f"  crops with a known species ({truth_is_species.sum()}): species right {exact[truth_is_species].mean():.4f}, "
      f"right group but not identified further {stayed_at_group[truth_is_species].mean():.4f}, "
      f"wrong {(~exact & ~stayed_at_group)[truth_is_species].mean():.4f}")
print(f"  crops known only at group level ({(~truth_is_species).sum()}): group right {group_right[~truth_is_species].mean():.4f} "
      f"(a species reported for them is counted as right if it is in the right group)")

#%% Plot the end-to-end confusion matrix: per group its species, then the group level; lines between the groups

present = set(y_true) | set(y_pred)
order, borders, border_names = [], [0], []
for gi, g in enumerate(group_classes):
    members = [c for c in [s for s, sg in zip(species_classes, species_group) if sg == gi] + [g] if c in present]
    if members:
        order += members
        borders.append(len(order))
        border_names.append(g)
groups_with_species = {group_classes[i] for i in species_group}
display = [f"{c} (group level)" if c in groups_with_species else c for c in order]
with np.errstate(invalid="ignore", divide="ignore"):
    cm = confusion_matrix(y_true, y_pred, labels=order, normalize="true")
cm = np.nan_to_num(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display)
size_in = max(8, 0.55 * len(order))
fig, ax = plt.subplots(figsize=(size_in, size_in))
disp.plot(ax=ax, xticks_rotation='vertical', cmap='Blues', colorbar=False, values_format='.2f')
plt.xticks(fontsize=11, rotation=90)
plt.yticks(fontsize=11, rotation=0)
plt.xlabel('Predicted', fontsize=15, fontweight='bold')
plt.ylabel('True', fontsize=15, fontweight='bold')
for border in borders:
    ax.axhline(border - 0.5, color='black', linewidth=1.5)
    ax.axvline(border - 0.5, color='black', linewidth=1.5)
for i, name in enumerate(border_names):
    if borders[i + 1] - borders[i] > 1:          # only name the groups with species
        mid_point = (borders[i] + borders[i + 1]) / 2 - 0.5
        ax.text(mid_point, -1, name, ha='center', va='bottom', fontsize=13, fontweight='bold')
        ax.text(len(order), mid_point, name, ha='left', va='center', fontsize=13, fontweight='bold', rotation=90)
# save before show(): after it the figure is empty
plt.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_confusion_matrix_hierarchical_f1_{end_f1:.4f}_acc_{end_acc:.4f}.png"), dpi=600, bbox_inches='tight')
plt.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_confusion_matrix_hierarchical_f1_{end_f1:.4f}_acc_{end_acc:.4f}.svg"), bbox_inches='tight')
show()

#%% Plot the group confusion matrix (group head)

cm_groups = confusion_matrix(test_group[has_group], group_predicted, labels=range(num_groups), normalize='true')
disp = ConfusionMatrixDisplay(confusion_matrix=np.nan_to_num(cm_groups), display_labels=group_classes)
fig, ax = plt.subplots(figsize=(max(8, 0.6 * num_groups), max(8, 0.6 * num_groups)))
disp.plot(ax=ax, xticks_rotation='vertical', cmap='Blues', colorbar=False, values_format='.2f')
plt.xticks(fontsize=12, rotation=90)
plt.yticks(fontsize=12, rotation=0)
plt.xlabel('Predicted group', fontsize=15)
plt.ylabel('True group', fontsize=15)
plt.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_confusion_matrix_groups_f1_{group_f1:.4f}_acc_{group_acc:.4f}.png"), dpi=300, bbox_inches='tight')
show()

#%%### TEST: organism / debris (as in train_debris_filter.py) ###
### Threshold tuned on the validation crops to miss at most MAX_MISSED_ORGANISMS of the organisms.
### Test set: only the crops tagged 'test' in FiftyOne -- the same crops as the test of train_debris_filter.py, so the
### numbers can be compared with the round-4 filter directly. A second report (below) uses the held-out ft1-labelled
### crops: crops the ft1 filter already let through, so the hard cases.

MAX_MISSED_ORGANISMS = 0.02   # sanity check: don't allow more than 50% of the organisms to be missed

val_organism = organism[val_index][val_pred["index"]]
p_val_organism = np.sort(val_pred["p_organism"][val_organism == 1])
k = int(np.floor(MAX_MISSED_ORGANISMS * len(p_val_organism)))       # organisms we are allowed to lose
THRESHOLD = float(np.nextafter(p_val_organism[k], -np.inf))         # just below the k-th lowest organism score
n_missed = int((p_val_organism <= THRESHOLD).sum())
print(f"Threshold tuned on {len(p_val_organism)} validation organisms to miss at most {MAX_MISSED_ORGANISMS:.0%}: "
      f"{THRESHOLD:.3f} (misses {n_missed} = {n_missed / len(p_val_organism):.1%} of them)")

test_tag_mask = is_test_tag[test_index][test_pred["index"]]
m = test_tag_mask & (test_organism >= 0)
y_test, test_probs = test_organism[m], test_pred["p_organism"][m]

y_pred = (test_probs > THRESHOLD).astype(int)
print(f"\n=== Held-out test crops (tagged '{TEST_TAG}') (n={len(y_test)}, {y_test.sum()} organism / {(1 - y_test).sum()} debris, threshold {THRESHOLD:.3f}) ===")
print(classification_report(y_test, y_pred, target_names=["debris", "organism"], digits=3))
print("confusion matrix [rows = true debris/organism, columns = predicted debris/organism]:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))
print(f"ROC AUC {roc_auc_score(y_test, test_probs):.3f}   average precision (organism) {average_precision_score(y_test, test_probs):.3f}")
print("\nFor comparison, the round-4 debris filter on the same 'test' crops: 32 errors (13 missed organisms, 19 debris let through) at threshold 0.5.")

### Second debris test: the held-out ft1-labelled crops (all passed the ft1 filter)
m_ft1 = is_ft1_test[test_index][test_pred["index"]] & ~test_tag_mask & (test_organism >= 0)
y_ft1, p_ft1 = test_organism[m_ft1], test_pred["p_organism"][m_ft1]
print(f"\n=== Held-out ft1-labelled crops (n={len(y_ft1)}, {y_ft1.sum()} organism / {(1 - y_ft1).sum()} debris, threshold {THRESHOLD:.3f}) ===")
print(classification_report(y_ft1, (p_ft1 > THRESHOLD).astype(int), labels=[0, 1], target_names=["debris", "organism"], digits=3, zero_division=0))
print(confusion_matrix(y_ft1, (p_ft1 > THRESHOLD).astype(int), labels=[0, 1]))
if 0 < y_ft1.sum() < len(y_ft1):
    print(f"ROC AUC {roc_auc_score(y_ft1, p_ft1):.3f}   average precision (organism) {average_precision_score(y_ft1, p_ft1):.3f}")

### Two stages, as organisms are counted: p_organism > THRESHOLD AND predicted group != Debris (apply_debris_filter.py
### keeps every crop past the filter, and marks the Debris ones as classified_debris).
### Shows how much debris the group head still removes after the filter, and how many organisms it loses doing so.
if debris_group_index >= 0:
    test_group_pred = test_pred["group_logits"].argmax(1)
    print(f"\n=== Debris filter alone vs. filter + group head (crops predicted '{DEBRIS_GROUP}' removed), threshold {THRESHOLD:.3f} ===")
    for name, mask in [(f"tagged '{TEST_TAG}'", m), ("ft1-labelled", m_ft1)]:
        y_two = test_organism[mask]
        filter_only = test_pred["p_organism"][mask] > THRESHOLD
        for stage, kept_pred in [("filter alone", filter_only),
                                 ("filter + group head", filter_only & (test_group_pred[mask] != debris_group_index))]:
            cm_two = confusion_matrix(y_two, kept_pred.astype(int), labels=[0, 1])
            print(f"  {name:<16} {stage:<20} missed organisms {cm_two[1, 0]:4d} / {cm_two[1].sum():<5d} "
                  f"debris let through {cm_two[0, 1]:4d} / {cm_two[0].sum()}")

# Confusion matrix
test_cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

plt.figure(figsize=(6, 5))
plt.imshow(test_cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title(f'Confusion Matrix ({RUN_NAME}, threshold {THRESHOLD:.3f})')
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['Debris', 'Organism'])
plt.yticks(tick_marks, ['Debris', 'Organism'])
thresh = test_cm.max() / 2.
for i, j in np.ndindex(test_cm.shape):
    plt.text(j, i, format(test_cm[i, j], 'd'),
             horizontalalignment="center",
             color="white" if test_cm[i, j] > thresh else "black")
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_test_debris_confusion_matrix.png"), dpi=300)   # before show(): after it the figure is empty
show()

# ROC curve and AUC, precision recall and AP
fpr, tpr, thresholds = roc_curve(y_test, test_probs)
AUC = auc(fpr, tpr)
precision, recall, thresholds_pr = precision_recall_curve(y_test, test_probs)
AP = average_precision_score(y_test, test_probs)

### The operating point of THRESHOLD on both curves
tpr_at_threshold = recall_score(y_test, y_pred)
fpr_at_threshold = test_cm[0, 1] / test_cm[0].sum()
precision_at_threshold = precision_score(y_test, y_pred, zero_division=0)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {AUC:.3f})')
plt.plot(fpr_at_threshold, tpr_at_threshold, 'ro', label=f'threshold {THRESHOLD:.3f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic, AUC = {:.3f}'.format(AUC))
plt.legend(loc="lower right")
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(recall, precision, label=f'Precision-Recall curve (AP = {AP:.3f})')
plt.plot(tpr_at_threshold, precision_at_threshold, 'ro', label=f'threshold {THRESHOLD:.3f}')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve, AP = {:.3f}'.format(AP))
plt.legend(loc="lower left")
plt.grid()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_test_debris_metrics.png"), dpi=300)
show()

### Plot the False Negatives
fn_mask = (y_test == 1) & (y_pred == 0)
fn_indices = np.where(m)[0][fn_mask]
if len(fn_indices) > 0:
    n_show = min(8, len(fn_indices))
    fig, axes = plt.subplots(1, n_show, figsize=(1.8 * n_show, 2.4))
    for i in range(n_show):
        idx = fn_indices[i]
        img = test_loader.dataset[test_pred["index"][idx]][0]
        axes[i].imshow(to_displayable(img), cmap="gray")
        axes[i].set_title(f"p_organism {test_probs[fn_mask][i]:.3f}\n{size_mm2[test_index][m][fn_mask][i]:.2f} mm2", fontsize=7)
        axes[i].axis("off")
    fig.suptitle(f"False negatives (organisms predicted as debris) in the held-out test crops (n={len(fn_indices)})")
    fig.tight_layout()
    fig.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_test_debris_false_negatives.png"), dpi=200)
    show()

### Plot False Positives
fp_mask = (y_test == 0) & (y_pred == 1)
fp_indices = np.where(m)[0][fp_mask]
if len(fp_indices) > 0:
    n_show = min(8, len(fp_indices))
    fig, axes = plt.subplots(1, n_show, figsize=(1.8 * n_show, 2.4))
    for i in range(n_show):
        idx = fp_indices[i]
        img = test_loader.dataset[test_pred["index"][idx]][0]
        axes[i].imshow(to_displayable(img), cmap="gray")
        axes[i].set_title(f"p_organism {test_probs[fp_mask][i]:.3f}\n{size_mm2[test_index][m][fp_mask][i]:.2f} mm2", fontsize=7)
        axes[i].axis("off")
    fig.suptitle(f"False positives (debris predicted as organisms) in the held-out test crops (n={len(fp_indices)})")
    fig.tight_layout()
    fig.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_test_debris_false_positives.png"), dpi=200)
    show()

#%%### EMBED THE FIFTYONE CROPS WITH THE FINE-TUNED MODEL ###
### Same format as build_fiftyone_dataset.py (ids, filepaths, L2-normalised float16 embeddings), so train_debris_filter.py
### only needs EMBEDDINGS_PATH set to this folder.

if EMBED_DATASET:
    os.makedirs(EMBEDDINGS_PATH, exist_ok=True)
    embed_dataset = fo.load_dataset(DATASET_NAME)          # all its crops (labelled or not), not only the training labels
    embed_ids = np.array(embed_dataset.values("id"))
    embed_paths = np.array(embed_dataset.values("filepath"))
    embed_sizes = (np.nan_to_num(object_areas(embed_paths), nan=1e-4).astype(np.float32) if SIZE_INPUT == "object_area"
                   else np.array(embed_dataset.values("size_mm2"), dtype=np.float32))
    embed_loader = ThreadedLoader(CropDataset(embed_paths, embed_sizes, transform=make_transform(USE_STEM)),
                                  batch_size=256, shuffle=False, num_threads=NUM_WORKERS)
    embed_start = time.time()
    result = predict(embed_loader, return_embeddings=True)
    order = np.argsort(result["index"])
    embeddings = result["embeddings"][order]
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    out_file = os.path.join(EMBEDDINGS_PATH, f"fiftyone_{DATASET_NAME}.npz")
    np.savez(out_file, ids=embed_ids, filepaths=embed_paths, embeddings=embeddings.astype(np.float16), model_file=model_file)
    print(f"Embedded {len(embed_ids)} crops in {(time.time() - embed_start) / 60:.1f} min -> {out_file}")
    print(f"Next: in train_debris_filter.py set EMBEDDINGS_PATH = r\"{EMBEDDINGS_PATH}\" and a new ROUND, and compare with round 4.")

### Terminal run: everything is done and saved; keep the figure windows open until they are closed
if not IN_NOTEBOOK and plt.get_fignums():
    print(f"\nDone. All figures are saved in {MODEL_PATH}; close the figure windows to end the script.")
    plt.show()
