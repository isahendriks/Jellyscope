#%%### PACKAGES ###
"""
Retrains the HEADS of a fine-tuned model (finetune_dinov2.py, BASE_MODEL = ft2) on the merged labels
(merge_labels.py), with the backbone frozen: the heads are trained on the embeddings embed_monitoring.py already saved
with that backbone, so nothing has to be re-embedded and apply_debris_filter.py can use the new model right away
(same FINETUNED_EMBEDDINGS_PATH, new FINETUNED_MODEL / RUN_NAME).

    debris head     organism vs debris, on every crop with an organism / debris label (also the v1 tags)
    group head      taxonomic group; Debris is a group too (debris that looks like an organism)
    species head    the species WITHIN a group, now with one extra class per group, '<group> - unspecified', trained
                    on the crops identified only to the group (copepod, fish, ...). Prediction: the group, then the
                    species if p(species | group) >= the threshold of that group, else the group name; predicting
                    '<group> - unspecified' also gives the group name
    unclear         p(best group) - p(second group) < UNCLEAR_MARGIN -> label 'unclear' (left out of the counts,
                    kept in FiftyOne to look at)

Thresholds, all tuned on the VALIDATION crops and saved with the model:
    species threshold per group   the one with the best macro F1 over the group's species + its group level
    debris threshold              misses at most MAX_MISSED_ORGANISMS of the validation organisms

Splits. Group = the track of the crop (same animal in consecutive frames), else the recording minute; a group is
always completely in one split. Crops the BASE_MODEL backbone was trained / validated on can't be test crops.
    test         crops tagged 'test' (e.g. the audit views of make_label_views.py) + the test crops of the base model
                 (so the numbers can be compared with it) + TEST_PERCENT of the new labels, + the rest of their groups
    validation   random groups, stratified by class, ~VAL_PERCENT of all crops
    training     the rest

Reports as finetune_dinov2.py: group head (report, confusion matrix, ROC curves per group), species head, end to
end (confusion matrix per group with group level and unclear), debris head (confusion matrix, ROC and PR curves,
false negatives / positives), and the same test crops with the BASE_MODEL heads for comparison.
Needs torch AND fiftyone 1.22.1 (the Pipeline_development .venv).
"""
import os
import re
import sys
import copy
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import fiftyone as fo
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, accuracy_score, precision_score,
                             recall_score, roc_auc_score, average_precision_score, roc_curve, auc,
                             precision_recall_curve)

sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope")
sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis")
from Manuscript_Analysis.functions.dinov2_model import (DinoV2MultiTask, load_model, save_model, hash_percent,
                                                        within_group_log_softmax, hierarchical_predict,
                                                        predict_with_saved, UNCLEAR_LABEL)
from embed_monitoring import load_embeddings

#%%### SETTINGS ###

RUN_NAME = "ft2h3"                 # name of this run (model file, plots) -- never overwrites an existing model
MODEL_PATH = r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis\finetuned_models"
BASE_MODEL = os.path.join(MODEL_PATH, "dinov2_multitask_ft2.pth")    # its backbone (frozen) + the embeddings it made
EMBEDDINGS_PATH = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\embeddings_dinov2_vitb14_reg_ft2"
RUN_FOLDER = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\Debris_filter_ft2"
LABEL_FILE = os.path.join(RUN_FOLDER, "merged_labels.csv")          # merge_labels.py (run it after labelling)
TRACKS_FILE = os.path.join(RUN_FOLDER, "kept_crops_tracked.csv")    # track_duplicates.py: groups for the splits
V1_DATASET, FT1_DATASET = "jellyscope_debris_filter_v1", "jellyscope_debris_filter_ft1"   # to read the base model's split ids

### Taxonomy: group -> species (as in merge_labels.py). Groups not in here (shrimp, crab, Penilia, ...) have no species.
TAXONOMY = {
    "Copepoda":   ["calanus", "centropages"],
    "Fish":       ["Labriidae", "gobiidae"],
    "Ctenophora": ["mnemiopsis", "mnemiopsis larvae", "pleurobrachia", "beroe"],
    "Snails":     ["snail_single", "snail_double"],
    "Oikopleura": ["oikopleura - full", "oikopleura - house"],
    "Debris":     ["debris - seagrass", "debris - red algae"],
}
DEBRIS_GROUP = "Debris"
DEBRIS_GROUP_V1 = "passed_filter"  # v1 'Debris' crops without a specific tag get the Debris group label if:
                                   #   "passed_filter" = the base model's debris filter kept them (they look like organisms)
                                   #   "none" = never (they only train the debris head)
UNSPECIFIED = " - unspecified"     # '<group> - unspecified' classes of the species head
MIN_GROUP_SAMPLES = 40             # groups with fewer crops: no group label (organism only)
MIN_SPECIES_SAMPLES = 40           # species with fewer crops: no species label (group only)
MIN_UNSPECIFIED_SAMPLES = 20       # group-level crops needed for an '<group> - unspecified' class
RARE_SPECIES_TO_UNSPECIFIED = False   # True: crops of too rare species (beroe, ...) train '<group> - unspecified'

### Splits
TEST_PERCENT = 15                  # share of the new labels (not seen by the base model) held out for the test
VAL_PERCENT = 15

### Training (heads only, on the saved embeddings)
HEAD_HIDDEN = 256
HEAD_DROPOUT = 0.2
INIT_FROM_BASE = True              # start the size encoder + debris head from the base model (group / species: new)
EPOCHS = 300                       # maximum; early stopping usually ends sooner
PATIENCE = 25
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
GROUP_LOSS_WEIGHT = 1.0            # total loss = debris + GROUP_LOSS_WEIGHT * group + SPECIES_LOSS_WEIGHT * species
SPECIES_LOSS_WEIGHT = 1.0
DEBRIS_AP_WEIGHT = 1.0             # validation score = group macro F1 + species macro F1 + DEBRIS_AP_WEIGHT * debris AP
SEED = 0

### Prediction thresholds
SPECIES_THRESHOLD_GRID = np.round(np.arange(0.0, 1.0001, 0.02), 2)   # tried per group on the validation crops
UNCLEAR_MARGIN = 0.1               # p(best group) - p(second) below this -> 'unclear'
MAX_MISSED_ORGANISMS = 0.01        # debris threshold: miss at most this share of the validation organisms (the
                                   # validation organisms are easier than the test ones: 5% gave a threshold of 0.999)
UNCLEAR_MARGINS_TO_SHOW = [0.05, 0.1, 0.15, 0.2, 0.3]   # test report: share unclear and accuracy per margin

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
model_file = os.path.join(MODEL_PATH, f"dinov2_multitask_{RUN_NAME}.pth")
if os.path.exists(model_file):
    raise SystemExit(f"{model_file} already exists: set a new RUN_NAME (or delete the file) so no model is overwritten")

IN_NOTEBOOK = "ipykernel" in sys.modules

def show():
    """plt.show() that does not stop the script in a terminal (see finetune_dinov2.py)."""
    if IN_NOTEBOOK:
        plt.show()
    else:
        plt.show(block=False)
        plt.pause(0.1)

#%%### LABELS ###

labels = pd.read_csv(LABEL_FILE)
print(f"{len(labels)} labelled crops in {LABEL_FILE}")
base_model, base_saved = load_model(BASE_MODEL, device)
size_input = base_saved.get("settings", {}).get("SIZE_INPUT", "box")

### Organism / debris
labels["organism"] = labels["organism"].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(-1).astype(int)

### Group: species / group-level / debris crops; v1-only debris crops as DEBRIS_GROUP_V1
labels["group"] = [g if lev in ("species", "group", "debris") and isinstance(g, str) else None
                   for g, lev in zip(labels["group"], labels["level"])]
labels["label"] = [l if isinstance(l, str) else None for l in labels["label"]]
if DEBRIS_GROUP_V1 == "passed_filter":
    v1_debris = (labels["level"] == "v1 only") & (labels["organism"] == 0) & labels["in_ft2_dataset"].astype(bool)
    labels.loc[v1_debris, "group"] = DEBRIS_GROUP
    print(f"  v1 debris crops the base filter kept -> group {DEBRIS_GROUP}: {v1_debris.sum()}")

group_counts = labels["group"].value_counts()
small_groups = group_counts[group_counts < MIN_GROUP_SAMPLES]
labels["group"] = [None if g in small_groups.index else g for g in labels["group"]]
print(f"  groups with < {MIN_GROUP_SAMPLES} crops -> organism only: {small_groups.to_dict()}")

### Species: the species where known; '<group> - unspecified' for the crops identified only to the group
species_to_group = {s: g for g, members in TAXONOMY.items() for s in members}
def species_target(row):
    if row["group"] is None or row["group"] not in TAXONOMY:
        return None
    if row["label"] in species_to_group:
        return row["label"]
    return row["group"] + UNSPECIFIED                      # group level ('copepod', plain 'debris', several species)
labels["species"] = [species_target(r) for r in labels[["group", "label"]].to_dict("records")]
counts = labels["species"].value_counts()
for s, m in counts.items():
    if s.endswith(UNSPECIFIED):
        if m < MIN_UNSPECIFIED_SAMPLES:
            labels.loc[labels["species"] == s, "species"] = None
    elif m < MIN_SPECIES_SAMPLES:
        labels.loc[labels["species"] == s, "species"] = (species_to_group[s] + UNSPECIFIED) if RARE_SPECIES_TO_UNSPECIFIED else None
### Groups need >= 2 species classes (with at least one real species) for a species head
per_group = labels.dropna(subset=["species"]).groupby("group")["species"].agg(lambda s: sorted(set(s)))
for g, classes in per_group.items():
    if len(classes) < 2 or all(c.endswith(UNSPECIFIED) for c in classes):
        labels.loc[labels["group"] == g, "species"] = None
        print(f"  {g}: only {classes} -> group label only")

### Only crops with a label for some head
labels = labels[(labels["organism"] >= 0) | labels["group"].notna()].reset_index(drop=True)

#%%### EMBEDDINGS ###

def day_of(path):
    m = re.search(r"frame_(\d{8})_", os.path.basename(path))
    return m.group(1) if m else None

labels["day"] = labels["original_filepath"].map(day_of)
position = {p: i for i, p in enumerate(labels["original_filepath"])}
embeddings = np.full((len(labels), base_model.embedder.embed_dim), np.nan, dtype=np.float32)
size_mm2 = np.full(len(labels), np.nan, dtype=np.float32)
available = {f[:-4] for f in os.listdir(os.path.join(EMBEDDINGS_PATH, "monitoring")) if f.endswith(".npz") and not f.endswith("_tmp.npz")}
for day in sorted(set(labels["day"].dropna()) & available):
    data = load_embeddings(output_path=EMBEDDINGS_PATH, days=[day])
    rows = [j for j, p in enumerate(data["paths"]) if str(p) in position]
    where = [position[str(data["paths"][j])] for j in rows]
    embeddings[where] = data["embeddings"][rows].astype(np.float32)
    size_mm2[where] = (data["object_area_mm2"] if size_input == "object_area" else data["size_mm2"])[rows]
found = ~np.isnan(embeddings[:, 0])
print(f"Embeddings found for {found.sum()} of {len(labels)} labelled crops (the rest: lab crops / days not embedded)")
labels, embeddings, size_mm2 = labels[found].reset_index(drop=True), embeddings[found], np.nan_to_num(size_mm2[found], nan=1e-4)

#%%### CLASSES ###

group_classes = [g for g in TAXONOMY if g in set(labels["group"].dropna())]
group_classes += sorted(set(labels["group"].dropna()) - set(group_classes), key=str.lower)
present_species = set(labels["species"].dropna())
species_classes = [s for g in group_classes for s in TAXONOMY.get(g, []) + [g + UNSPECIFIED] if s in present_species]
group_to_index = {g: i for i, g in enumerate(group_classes)}
class_to_index = {c: i for i, c in enumerate(species_classes)}
group_of_species = lambda s: s[:-len(UNSPECIFIED)] if s.endswith(UNSPECIFIED) else species_to_group[s]
species_group = np.array([group_to_index[group_of_species(s)] for s in species_classes])
unspecified_mask = np.array([s.endswith(UNSPECIFIED) for s in species_classes])
num_groups, num_classes = len(group_classes), len(species_classes)
debris_group_index = group_to_index.get(DEBRIS_GROUP, -1)
organism_groups = [i for i in range(num_groups) if i != debris_group_index]
organism_species = [i for i in range(num_classes) if species_group[i] != debris_group_index]

organism = labels["organism"].to_numpy(dtype=int)
group = labels["group"].map(group_to_index).fillna(-1).to_numpy(dtype=int)
species = labels["species"].map(class_to_index).fillna(-1).to_numpy(dtype=int)
paths = labels["original_filepath"].to_numpy()

#%%### SPLITS ###

### Split groups: the track (base model's run), else the recording minute
track_of = {}
if os.path.exists(TRACKS_FILE):
    tracks = pd.read_csv(TRACKS_FILE, usecols=["original_filepath", "track_id"])
    track_of = dict(zip(tracks["original_filepath"], tracks["track_id"]))
def split_group(path):
    if path in track_of and track_of[path] >= 0:
        return f"{day_of(path)}_track{int(track_of[path])}"
    minute = re.search(r"frame_(\d{8})_(\d{4})\d{2}_", os.path.basename(path))
    return f"{minute.group(1)}_{minute.group(2)}" if minute else path
split_groups = np.array([split_group(p) for p in paths])

### The base model's splits (its saved ids are 'v1:<id>' / 'ft1:<id>')
path_of_id = {}
for prefix, name, field in [("v1", V1_DATASET, "filepath"), ("ft1", FT1_DATASET, "original_filepath")]:
    ds = fo.load_dataset(name)
    path_of_id.update({f"{prefix}:{i}": p for i, p in zip(ds.values("id"), ds.values(field))})
base_paths = {split: {path_of_id.get(str(i)) for i in base_saved.get(f"{split}_ids", [])} - {None} for split in ["train", "val", "test"]}
seen = np.isin(paths, list(base_paths["train"] | base_paths["val"]))
seen = np.isin(split_groups, split_groups[seen])                       # and the rest of their groups
base_test = np.isin(paths, list(base_paths["test"]))
### Labels set in ft2 or a newer dataset ('ft2', 'ft2 (changed ft1)', 'ft2h2', ...), not those only confirming ft1
new_label = (~labels["source"].str.startswith(("ft1", "v1")) & ~labels["source"].str.contains("=")).to_numpy()
test_tag = labels["test"].astype(bool).to_numpy()
seed_test = (test_tag | base_test | (new_label & np.array([hash_percent(g) < TEST_PERCENT for g in split_groups]))) & ~seen
is_test = np.isin(split_groups, split_groups[seed_test]) & ~seen
print(f"Test: {(test_tag & ~seen).sum()} tagged 'test', {(base_test & ~seen).sum()} base-model test crops, "
      f"{(seed_test & new_label & ~test_tag & ~base_test).sum()} new labels held out -> {is_test.sum()} crops with their groups "
      f"({(test_tag & seen).sum()} 'test'-tagged crops were seen by the base model: not in the test)")

rest = np.where(~is_test)[0]
strata = np.where(species[rest] >= 0, species[rest], np.where(group[rest] >= 0, num_classes + group[rest],
                                                              num_classes + num_groups + organism[rest]))
n_val_splits = max(2, round(len(rest) / (VAL_PERCENT / 100 * len(labels))))
fit_pos, val_pos = next(StratifiedGroupKFold(n_splits=n_val_splits, shuffle=True, random_state=SEED).split(rest, strata, split_groups[rest]))
train_index, val_index, test_index = rest[fit_pos], rest[val_pos], np.where(is_test)[0]
for (a, ia), (b, ib) in [(("train", train_index), ("val", val_index)), (("train", train_index), ("test", test_index)),
                         (("val", val_index), ("test", test_index))]:
    assert not set(split_groups[ia]) & set(split_groups[ib]), f"a group is in both {a} and {b}"

#%%### TRAINING DATA ###

columns = ["train", "validation", "test", "total"]
def count_row(mask):
    return [int(mask[i].sum()) for i in (train_index, val_index, test_index)] + [int(mask.sum())]
def table(masks, index):
    t = pd.DataFrame([count_row(m) for m in masks], index=index, columns=columns)
    t.loc["TOTAL"] = t.sum()
    return t
print(f"\n=== Group head: {num_groups} groups ===")
print(table([group == i for i in range(num_groups)], group_classes).to_string())
print(f"\n=== Species head: {num_classes} classes within {len(set(species_group))} groups ===")
print(table([species == i for i in range(num_classes)], [f"{group_classes[species_group[i]]} / {s}" for i, s in enumerate(species_classes)]).to_string())
print("\n=== Debris head ===")
print(table([organism == 1, organism == 0], ["organism", "debris"]).to_string())
for name, index in [("validation", val_index), ("test", test_index)]:
    missing = [c for i, c in enumerate(group_classes) if not np.any(group[index] == i)] + \
              [c for i, c in enumerate(species_classes) if not np.any(species[index] == i)]
    if missing:
        print(f"WARNING: no {name} crops for {missing}")

#%%### MODEL, LOSSES ###

config = base_saved["config"]
model = DinoV2MultiTask(num_classes, config["model_name"], use_stem=config["use_stem"], stem_channels=config["stem_channels"],
                        hidden=HEAD_HIDDEN, dropout=HEAD_DROPOUT, pretrained=False, num_groups=num_groups,
                        proj_dim=config.get("proj_dim"))
### The base model's backbone + projection (frozen, unchanged), and optionally its size encoder + debris head
keep = ("embedder.", "projection.") + (("size_encoder.", "debris_head.") if INIT_FROM_BASE else ())
own_state = model.state_dict()
start_state = {k: v for k, v in base_saved["state_dict"].items() if k.startswith(keep) and k in own_state and v.shape == own_state[k].shape}
model.load_state_dict(start_state, strict=False)
model = model.to(device)
del base_model
torch.cuda.empty_cache()
heads = [model.size_encoder, model.debris_head, model.group_head, model.species_head]
for p in model.parameters():
    p.requires_grad = False
for h in heads:
    for p in h.parameters():
        p.requires_grad = True
print(f"Loaded {len(start_state)} weights from {BASE_MODEL}; trained: size encoder, debris, group and species heads")

X = torch.tensor(embeddings, device=device)
S = torch.tensor(size_mm2, device=device)
organism_t, group_t, species_t = (torch.as_tensor(a, device=device) for a in (organism, group, species))
species_group_t = torch.as_tensor(species_group, device=device)

def class_weights(y, n):
    c = np.bincount(y[y >= 0], minlength=n).astype(np.float32)
    return torch.tensor(c.sum() / (n * np.maximum(c, 1)), device=device)
species_weights = class_weights(species[train_index], num_classes)
group_loss_fn = nn.CrossEntropyLoss(weight=class_weights(group[train_index], num_groups), label_smoothing=LABEL_SMOOTHING)
pos_weight = torch.tensor(np.sum(organism[train_index] == 0) / max(np.sum(organism[train_index] == 1), 1), device=device)
debris_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

def species_loss_within_group(species_logits, target):
    """Cross-entropy of p(species | true group), label smoothing within the group, class-weighted (finetune_dinov2.py)."""
    allowed = species_group_t[None, :] == species_group_t[target][:, None]
    log_p = within_group_log_softmax(species_logits, allowed).masked_fill(~allowed, 0.0)
    soft = allowed.float() * (LABEL_SMOOTHING / allowed.sum(1, keepdim=True).float())
    soft[torch.arange(len(target), device=device), target] += 1 - LABEL_SMOOTHING
    w = species_weights[target]
    return (w * -(soft * log_p).sum(1)).sum() / w.sum()

def losses(out, rows):
    o, g, s = organism_t[rows], group_t[rows], species_t[rows]
    zero = out["organism"].sum() * 0
    parts = dict(debris=debris_loss_fn(out["organism"][o >= 0], o[o >= 0].float()) if (o >= 0).any() else zero,
                 group=group_loss_fn(out["group"][g >= 0], g[g >= 0]) if (g >= 0).any() else zero,
                 species=species_loss_within_group(out["species"][s >= 0], s[s >= 0]) if (s >= 0).any() else zero)
    parts["total"] = parts["debris"] + GROUP_LOSS_WEIGHT * parts["group"] + SPECIES_LOSS_WEIGHT * parts["species"]
    return parts

@torch.no_grad()
def predict(index):
    model.eval()
    rows = torch.as_tensor(index, device=device)
    out = model.forward_all(X[rows], S[rows])
    return dict(species_logits=out["species"].float().cpu().numpy(), group_logits=out["group"].float().cpu().numpy(),
                p_organism=torch.sigmoid(out["organism"].float()).cpu().numpy(), out=out)

def species_within_true_group(species_logits, target):
    allowed = species_group[None, :] == species_group[target][:, None]
    return np.where(allowed, species_logits, -np.inf).argmax(1)

def evaluate(index):
    pred = predict(index)
    parts = losses(pred["out"], torch.as_tensor(index, device=device))
    o, g, s = organism[index], group[index], species[index]
    p = pred["p_organism"]
    gp = pred["group_logits"][g >= 0].argmax(1)
    return dict(loss=parts["total"].item(), debris_loss=parts["debris"].item(), group_loss=parts["group"].item(),
                species_loss=parts["species"].item(),
                debris_auc=roc_auc_score(o[o >= 0], p[o >= 0]), debris_ap=average_precision_score(o[o >= 0], p[o >= 0]),
                group_f1=f1_score(g[g >= 0], gp, labels=organism_groups, average="macro", zero_division=0),
                species_f1=f1_score(s[s >= 0], species_within_true_group(pred["species_logits"][s >= 0], s[s >= 0]),
                                    labels=organism_species, average="macro", zero_division=0))

#%%### TRAIN ###

optimizer = torch.optim.AdamW([p for h in heads for p in h.parameters()], lr=LR, weight_decay=WEIGHT_DECAY)
history = {k: [] for k in ["train_loss", "val_loss", "val_debris_auc", "val_debris_ap", "val_group_f1", "val_species_f1", "val_score"]}
best_score, best_epoch, best_state, waited = -np.inf, None, None, 0
start_time = time.time()
for epoch in range(EPOCHS):
    model.train()
    order = torch.as_tensor(np.random.permutation(train_index), device=device)
    running, n_seen = 0.0, 0
    for start in range(0, len(order), BATCH_SIZE):
        rows = order[start:start + BATCH_SIZE]
        out = model.forward_all(X[rows], S[rows])
        parts = losses(out, rows)
        optimizer.zero_grad(set_to_none=True)
        parts["total"].backward()
        optimizer.step()
        running += parts["total"].item() * len(rows)
        n_seen += len(rows)
    val = evaluate(val_index)
    score = val["group_f1"] + val["species_f1"] + DEBRIS_AP_WEIGHT * val["debris_ap"]
    for k, v in [("train_loss", running / n_seen), ("val_loss", val["loss"]), ("val_debris_auc", val["debris_auc"]),
                 ("val_debris_ap", val["debris_ap"]), ("val_group_f1", val["group_f1"]), ("val_species_f1", val["species_f1"]),
                 ("val_score", score)]:
        history[k].append(v)
    if score > best_score:
        best_score, best_epoch, best_state, waited = score, epoch + 1, copy.deepcopy(model.state_dict()), 0
    else:
        waited += 1
    if epoch % 10 == 0 or waited == 0:
        print(f"Epoch {epoch + 1}: train loss {running / n_seen:.4f} | val loss {val['loss']:.4f} | debris AP {val['debris_ap']:.4f} | "
              f"group F1 {val['group_f1']:.4f}, species F1 {val['species_f1']:.4f} | score {score:.4f}" + (" *" if waited == 0 else ""))
    if waited >= PATIENCE:
        print(f"Early stopping at epoch {epoch + 1}")
        break
model.load_state_dict(best_state)
print(f"Best epoch {best_epoch}, validation score {best_score:.4f}, {(time.time() - start_time):.0f} s")

epochs_axis = np.arange(1, len(history["train_loss"]) + 1)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].plot(epochs_axis, history["train_loss"], label="train")
axes[0].plot(epochs_axis, history["val_loss"], label="validation")
axes[0].set_ylabel("loss")
axes[1].plot(epochs_axis, history["val_debris_auc"], label="debris ROC AUC")
axes[1].plot(epochs_axis, history["val_debris_ap"], label="debris AP (organism)")
axes[2].plot(epochs_axis, history["val_group_f1"], label="group macro F1 (organism groups)")
axes[2].plot(epochs_axis, history["val_species_f1"], label="species macro F1 (within group)")
for ax in axes:
    ax.axvline(best_epoch, color="grey", linestyle="--", label=f"best epoch ({best_epoch})")
    ax.set_xlabel("epoch"); ax.grid(); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_history.png"), dpi=200)
show()

#%%### THRESHOLDS (validation crops) ###

val_pred, test_pred = predict(val_index), predict(test_index)

def true_labels(index):
    """The label a crop should get: its species, else its group (also for '<group> - unspecified'), else None."""
    names = np.array(species_classes + [""], dtype=object)[species[index]]
    groups_ = np.array(group_classes + [""], dtype=object)[group[index]]
    use_species = (species[index] >= 0) & ~np.append(unspecified_mask, False)[species[index]]
    return np.where(use_species, names, np.where(group[index] >= 0, groups_, None))

def predict_labels(pred, thresholds, unclear_margin=None):
    return hierarchical_predict(torch.tensor(pred["group_logits"]), torch.tensor(pred["species_logits"]), species_group,
                                group_classes, species_classes, thresholds, unspecified=unspecified_mask,
                                unclear_margin=unclear_margin)

### Species threshold per group: best macro F1 over the group's species + its group level, on the validation crops
species_thresholds = np.full(num_groups, 0.5)
val_true = true_labels(val_index)
print("=== Species threshold per group (validation): report the species if p(species | group) >= threshold ===")
for gi in sorted(set(species_group)):
    g = group_classes[gi]
    in_group = group[val_index] == gi
    if in_group.sum() == 0:
        print(f"  {g:<12} no validation crops: 0.5")
        continue
    names = [s for s, sg, u in zip(species_classes, species_group, unspecified_mask) if sg == gi and not u] + [g]
    scores = []
    for t in SPECIES_THRESHOLD_GRID:
        th = species_thresholds.copy()
        th[gi] = t
        lab = predict_labels(val_pred, th)["label"][in_group]
        scores.append(f1_score(val_true[in_group].astype(str), lab, labels=names, average="macro", zero_division=0))
    scores = np.array(scores)
    best = SPECIES_THRESHOLD_GRID[np.argmax(scores)]                  # the lowest threshold with the best F1
    species_thresholds[gi] = best
    f1_05 = scores[np.argmin(np.abs(SPECIES_THRESHOLD_GRID - 0.5))]
    print(f"  {g:<12} {in_group.sum():>4} crops: threshold {best:.2f} (macro F1 {scores.max():.3f}; at 0.50: {f1_05:.3f})")

### Debris threshold: miss at most MAX_MISSED_ORGANISMS of the validation organisms
p_val_org = np.sort(val_pred["p_organism"][organism[val_index] == 1])
k = int(np.floor(MAX_MISSED_ORGANISMS * len(p_val_org)))
DEBRIS_THRESHOLD = float(np.nextafter(p_val_org[k], -np.inf))
print(f"Debris threshold (misses at most {MAX_MISSED_ORGANISMS:.0%} of {len(p_val_org)} validation organisms): {DEBRIS_THRESHOLD:.4f}")

#%%### SAVE THE MODEL ###

save_model(model_file, model, species_classes=species_classes, group_classes=group_classes, species_group=species_group,
           debris_group=DEBRIS_GROUP if debris_group_index >= 0 else None, unspecified_species=[s for s, u in zip(species_classes, unspecified_mask) if u],
           species_thresholds=species_thresholds.tolist(), unclear_margin=UNCLEAR_MARGIN, debris_threshold=DEBRIS_THRESHOLD,
           contrast_classes=base_saved.get("contrast_classes"), base_model=BASE_MODEL, embeddings_path=EMBEDDINGS_PATH,
           label_file=LABEL_FILE, best_epoch=best_epoch, best_val_score=best_score, history=history,
           train_paths=paths[train_index], val_paths=paths[val_index], test_paths=paths[test_index],
           settings={**base_saved.get("settings", {}), **{k: v for k, v in globals().items() if k.isupper() and not k.startswith("_")
                                                           and isinstance(v, (int, float, str, bool, dict, list, type(None)))}})
print(f"Saved {model_file}\n  -> apply_debris_filter.py: FINETUNED_MODEL = this file, FINETUNED_EMBEDDINGS_PATH unchanged, new RUN_NAME")

#%%### TEST: group head ###

test_true = true_labels(test_index)
has_group = group[test_index] >= 0
group_pred = test_pred["group_logits"][has_group].argmax(1)
y_group = group[test_index][has_group]
group_acc, group_f1 = accuracy_score(y_group, group_pred), f1_score(y_group, group_pred, labels=organism_groups, average="macro", zero_division=0)
print(f"\n=== Group head ({has_group.sum()} test crops): accuracy {group_acc:.4f}, macro F1 (organism groups) {group_f1:.4f} ===")
print(classification_report(y_group, group_pred, labels=range(num_groups), target_names=group_classes, digits=3, zero_division=0))

cm_groups = np.nan_to_num(confusion_matrix(y_group, group_pred, labels=range(num_groups), normalize="true"))
fig, ax = plt.subplots(figsize=(max(8, 0.6 * num_groups), max(8, 0.6 * num_groups)))
ax.imshow(cm_groups, cmap="Blues", vmin=0, vmax=1)
for i, j in np.ndindex(cm_groups.shape):
    ax.text(j, i, f"{cm_groups[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if cm_groups[i, j] > 0.5 else "black")
ax.set_xticks(range(num_groups), group_classes, rotation=90); ax.set_yticks(range(num_groups), group_classes)
n_per_group = np.bincount(y_group, minlength=num_groups)
ax.set_yticks(range(num_groups), [f"{g} (n={c})" for g, c in zip(group_classes, n_per_group)])
ax.set_xlabel("Predicted group", fontsize=15); ax.set_ylabel("True group", fontsize=15)
fig.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_confusion_matrix_groups_f1_{group_f1:.4f}_acc_{group_acc:.4f}.png"), dpi=300, bbox_inches="tight")
show()

### ROC curves of the group head, one against the rest
p_groups = torch.softmax(torch.tensor(test_pred["group_logits"][has_group]), dim=1).numpy()
fig, ax = plt.subplots(figsize=(7, 6))
for gi, g in enumerate(group_classes):
    y = (y_group == gi).astype(int)
    if 0 < y.sum() < len(y):
        fpr, tpr, _ = roc_curve(y, p_groups[:, gi])
        ax.plot(fpr, tpr, label=f"{g} (AUC {auc(fpr, tpr):.3f}, n={y.sum()})", linestyle="--" if gi == debris_group_index else "-")
ax.plot([0, 1], [0, 1], "k:")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("Group head: ROC per group (one vs. rest), test crops")
ax.legend(fontsize=7, loc="lower right"); ax.grid()
fig.tight_layout()
fig.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_test_group_roc.png"), dpi=300)
show()

#%%### TEST: species head, given the true group ###

has_species = species[test_index] >= 0
sp_pred = species_within_true_group(test_pred["species_logits"][has_species], species[test_index][has_species])
print(f"=== Species head, given the true group ({has_species.sum()} test crops): accuracy "
      f"{accuracy_score(species[test_index][has_species], sp_pred):.4f}, macro F1 "
      f"{f1_score(species[test_index][has_species], sp_pred, average='macro'):.4f} ===")
print(classification_report(species[test_index][has_species], sp_pred, labels=range(num_classes), digits=3, zero_division=0,
                            target_names=[f"{group_classes[species_group[i]]} / {s}" for i, s in enumerate(species_classes)]))

#%%### TEST: end to end (group, species with the tuned thresholds, unclear) ###

hier = predict_labels(test_pred, species_thresholds, UNCLEAR_MARGIN)
plain = predict_labels(test_pred, 0.5)                                # for comparison: one threshold of 0.5, no unclear
m = test_true != None
y_true, y_pred = test_true[m].astype(str), hier["label"][m]
unclear = hier["unclear"][m]
group_right = hier["group"][m] == group[test_index][m]
end_acc, end_f1 = accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0)
plain_f1 = f1_score(y_true, plain["label"][m], labels=sorted(set(y_true)), average="macro", zero_division=0)
print(f"=== End to end ({m.sum()} test crops; tuned species thresholds, unclear if group margin < {UNCLEAR_MARGIN}) ===")
print(f"  exact label right {end_acc:.4f}, macro F1 {end_f1:.4f}   (one threshold 0.5 and no 'unclear': macro F1 {plain_f1:.4f})")
print(f"  unclear: {unclear.sum()} crops ({unclear.mean():.1%}); group right among them {group_right[unclear].mean() if unclear.any() else float('nan'):.3f}, "
      f"among the rest {group_right[~unclear].mean():.3f}")
print(f"  without the unclear crops: exact label right {accuracy_score(y_true[~unclear], y_pred[~unclear]):.4f}, group right {group_right[~unclear].mean():.4f}")
### Other margins: how many crops become unclear, and how often their group was right anyway
margin = hier["margin"][m]
margin_table = pd.DataFrame([dict(margin=u, unclear=(margin < u).mean(), group_right_unclear=group_right[margin < u].mean() if (margin < u).any() else np.nan,
                                  group_right_rest=group_right[margin >= u].mean()) for u in UNCLEAR_MARGINS_TO_SHOW])
print("  unclear margin: share unclear / group right among the unclear / among the rest")
print(margin_table.round(3).to_string(index=False))
print(f"  test crops from the base model's test {np.isin(paths[test_index][m], list(base_paths['test'])).sum()}: group right "
      f"{group_right[np.isin(paths[test_index][m], list(base_paths['test']))].mean():.3f}; new labels: group right "
      f"{group_right[new_label[test_index][m]].mean() if new_label[test_index][m].any() else float('nan'):.3f}")

### Confusion matrix: per group its species, then the group level; one extra column 'unclear'
order, borders, border_names = [], [0], []
present = set(y_true) | set(y_pred)
for gi, g in enumerate(group_classes):
    members = [c for c in [s for s, sg, u in zip(species_classes, species_group, unspecified_mask) if sg == gi and not u] + [g] if c in present]
    if members:
        order += members
        borders.append(len(order))
        border_names.append(g)
columns_ = order + [UNCLEAR_LABEL]
cm = confusion_matrix(y_true, y_pred, labels=columns_)[:len(order)]
with np.errstate(invalid="ignore", divide="ignore"):
    cm_norm = np.nan_to_num(cm / cm.sum(1, keepdims=True))
groups_with_species = {group_classes[i] for i in set(species_group)}
display = [f"{c} (group level)" if c in groups_with_species else c for c in order]
size_in = max(8, 0.55 * len(columns_))
fig, ax = plt.subplots(figsize=(size_in, size_in))
ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
for i, j in np.ndindex(cm_norm.shape):
    ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if cm_norm[i, j] > 0.5 else "black")
ax.set_xticks(range(len(columns_)), display + [UNCLEAR_LABEL], rotation=90, fontsize=11)
ax.set_yticks(range(len(order)), [f"{d} (n={n})" for d, n in zip(display, cm.sum(1))], fontsize=11)
ax.set_xlabel("Predicted", fontsize=15, fontweight="bold"); ax.set_ylabel("True", fontsize=15, fontweight="bold")
for b in borders:
    ax.axhline(b - 0.5, color="black", linewidth=1.5); ax.axvline(b - 0.5, color="black", linewidth=1.5)
for i, name in enumerate(border_names):
    if borders[i + 1] - borders[i] > 1:
        mid = (borders[i] + borders[i + 1]) / 2 - 0.5
        ax.text(mid, -1, name, ha="center", va="bottom", fontsize=13, fontweight="bold")
        ax.text(len(columns_) - 0.3, mid, name, ha="left", va="center", fontsize=13, fontweight="bold", rotation=90)
plt.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_confusion_matrix_hierarchical_f1_{end_f1:.4f}_acc_{end_acc:.4f}.png"), dpi=600, bbox_inches="tight")
plt.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_confusion_matrix_hierarchical_f1_{end_f1:.4f}_acc_{end_acc:.4f}.svg"), bbox_inches="tight")
show()

#%%### TEST: organism / debris ###

o_test = organism[test_index]
mo = o_test >= 0
y_test, test_probs = o_test[mo], test_pred["p_organism"][mo]
y_hat = (test_probs > DEBRIS_THRESHOLD).astype(int)
print(f"\n=== Debris head on the test crops (n={len(y_test)}, {y_test.sum()} organism / {(1 - y_test).sum()} debris, threshold {DEBRIS_THRESHOLD:.4f}) ===")
print(classification_report(y_test, y_hat, labels=[0, 1], target_names=["debris", "organism"], digits=3, zero_division=0))
test_cm = confusion_matrix(y_test, y_hat, labels=[0, 1])
print(test_cm)
print(f"ROC AUC {roc_auc_score(y_test, test_probs):.4f}   average precision (organism) {average_precision_score(y_test, test_probs):.4f}")
if debris_group_index >= 0:
    test_group_all = test_pred["group_logits"].argmax(1)[mo]
    for stage, kept_pred in [("filter alone", y_hat == 1), ("filter + group head", (y_hat == 1) & (test_group_all != debris_group_index))]:
        c = confusion_matrix(y_test, kept_pred.astype(int), labels=[0, 1])
        print(f"  {stage:<20} missed organisms {c[1, 0]:4d} / {c[1].sum():<5d} debris let through {c[0, 1]:4d} / {c[0].sum()}")

plt.figure(figsize=(6, 5))
plt.imshow(test_cm, interpolation="nearest", cmap=plt.cm.Blues)
plt.title(f"Confusion Matrix ({RUN_NAME}, threshold {DEBRIS_THRESHOLD:.3f})")
plt.colorbar()
plt.xticks([0, 1], ["Debris", "Organism"]); plt.yticks([0, 1], ["Debris", "Organism"])
for i, j in np.ndindex(test_cm.shape):
    plt.text(j, i, format(test_cm[i, j], "d"), ha="center", color="white" if test_cm[i, j] > test_cm.max() / 2 else "black")
plt.ylabel("True label"); plt.xlabel("Predicted label")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_test_debris_confusion_matrix.png"), dpi=300)
show()

fpr, tpr, _ = roc_curve(y_test, test_probs)
precision, recall, _ = precision_recall_curve(y_test, test_probs)
AUC, AP = auc(fpr, tpr), average_precision_score(y_test, test_probs)
tpr_at, fpr_at, prec_at = recall_score(y_test, y_hat), test_cm[0, 1] / max(test_cm[0].sum(), 1), precision_score(y_test, y_hat, zero_division=0)
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {AUC:.3f})")
plt.plot(fpr_at, tpr_at, "ro", label=f"threshold {DEBRIS_THRESHOLD:.3f}")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title(f"Receiver Operating Characteristic, AUC = {AUC:.3f}")
plt.legend(loc="lower right"); plt.grid()
plt.subplot(1, 2, 2)
plt.plot(recall, precision, label=f"Precision-Recall curve (AP = {AP:.3f})")
plt.plot(tpr_at, prec_at, "ro", label=f"threshold {DEBRIS_THRESHOLD:.3f}")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"Precision-Recall Curve, AP = {AP:.3f}")
plt.legend(loc="lower left"); plt.grid()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_test_debris_metrics.png"), dpi=300)
show()

### False negatives / positives (the raw crop files)
for name, mask, what in [("false_negatives", (y_test == 1) & (y_hat == 0), "organisms predicted as debris"),
                         ("false_positives", (y_test == 0) & (y_hat == 1), "debris predicted as organisms")]:
    idx = np.where(mo)[0][mask]
    if len(idx) == 0:
        continue
    n_show = min(8, len(idx))
    fig, axes = plt.subplots(1, n_show, figsize=(1.8 * n_show, 2.4), squeeze=False)
    for i in range(n_show):
        r = test_index[idx[i]]
        axes[0, i].imshow(plt.imread(paths[r]), cmap="gray")
        axes[0, i].set_title(f"p_organism {test_pred['p_organism'][idx[i]]:.3f}\n{size_mm2[r]:.2f} mm2", fontsize=7)
        axes[0, i].axis("off")
    fig.suptitle(f"{what.capitalize()} in the test crops (n={len(idx)})")
    fig.tight_layout()
    fig.savefig(os.path.join(MODEL_PATH, f"{RUN_NAME}_test_debris_{name}.png"), dpi=200)
    show()

#%%### COMPARISON: the base model's heads on the same test crops ###

base_model, _ = load_model(BASE_MODEL, device)
with torch.no_grad():
    rows = torch.as_tensor(test_index, device=device)
    base_out = base_model.forward_all(X[rows], S[rows])
base_hier = predict_with_saved(base_out["group"].float().cpu(), base_out["species"].float().cpu(), base_saved)
base_group_names = np.array(base_saved["group_classes"], dtype=object)[base_hier["group"]]
true_group_names = np.array(group_classes + [""], dtype=object)[group[test_index]]
base_p_org = torch.sigmoid(base_out["organism"].float()).cpu().numpy()
base_threshold = base_saved.get("debris_threshold", 0.085)
new_group_names = np.array(group_classes, dtype=object)[test_pred["group_logits"].argmax(1)]
gm = group[test_index] >= 0
names = sorted(set(true_group_names[gm]) - {DEBRIS_GROUP})
comparison = pd.DataFrame({
    "group accuracy": [accuracy_score(true_group_names[gm], base_group_names[gm]), accuracy_score(true_group_names[gm], new_group_names[gm])],
    "group macro F1 (organisms)": [f1_score(true_group_names[gm], base_group_names[gm], labels=names, average="macro", zero_division=0),
                                   f1_score(true_group_names[gm], new_group_names[gm], labels=names, average="macro", zero_division=0)],
    "debris ROC AUC": [roc_auc_score(y_test, base_p_org[mo]), AUC], "debris AP": [average_precision_score(y_test, base_p_org[mo]), AP],
    "missed organisms": [int(((base_p_org[mo] <= base_threshold) & (y_test == 1)).sum()), int(test_cm[1, 0])],
    "debris let through": [int(((base_p_org[mo] > base_threshold) & (y_test == 0)).sum()), int(test_cm[0, 1])],
}, index=[f"base ({os.path.basename(BASE_MODEL)}, threshold {base_threshold})", f"{RUN_NAME} (threshold {DEBRIS_THRESHOLD:.3f})"])
print(f"\n=== Base model vs {RUN_NAME} on the same {len(test_index)} test crops (groups the base model doesn't know count as wrong for it) ===")
print(comparison.round(4).T.to_string())
### Debris filter at the same operating point: the new head's threshold set to miss as many test organisms as the base
base_missed = int(((base_p_org[mo] <= base_threshold) & (y_test == 1)).sum())
matched = np.sort(test_probs[y_test == 1])[base_missed] if base_missed < (y_test == 1).sum() else 0.0
print(f"At the same number of missed organisms ({base_missed}): debris let through base "
      f"{int(((base_p_org[mo] > base_threshold) & (y_test == 0)).sum())}, {RUN_NAME} {int(((test_probs >= matched) & (y_test == 0)).sum())} "
      f"(threshold {matched:.4f}; for comparison only, chosen on the test crops)")

if not IN_NOTEBOOK and plt.get_fignums():
    print(f"\nDone. All figures are saved in {MODEL_PATH}; close the figure windows to end the script.")
    plt.show()

