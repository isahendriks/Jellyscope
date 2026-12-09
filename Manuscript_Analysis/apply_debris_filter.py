#%%### PACKAGES ###
"""
Runs the debris filter over all embedded monitoring crops, with either
    - the fine-tuned DINOv2 from finetune_dinov2.py (FINETUNED_MODEL set): its own debris head AND species head,
      on the embeddings embed_monitoring.py made with that model (FINETUNED_EMBEDDINGS_PATH), or
    - a linear head from train_debris_filter.py (FINETUNED_MODEL = None), on the original DINOv2 embeddings.

    - scores every crop (p_organism, and the group + species with the fine-tuned model) per day: <OUT_FOLDER>\scores\<day>.npz
    - copies every crop that passes the debris filter to:                                   <OUT_FOLDER>\<day>\<crop>.png
    - saves a list of the kept crops:                                                        <OUT_FOLDER>\kept_crops.csv
    - builds a FiftyOne dataset with the kept crops (with a 2D UMAP and a similarity index) to inspect them
    Models with a Debris class in the group head (ft3 and later): the kept crops the group head classifies as Debris are
    kept too, but marked (classified_debris = True), so they can be inspected and left out when counting organisms.

Nothing is re-embedded: it uses the embeddings saved by embed_monitoring.py.
Needs torch AND fiftyone 1.22.1 in the same environment (the FiftyOne datasets were last written with 1.22.1).
"""
import os
import sys
import glob
import shutil
import time

import numpy as np
import pandas as pd
import torch
import fiftyone as fo
import fiftyone.brain as fob
from sklearn.decomposition import PCA

sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope")
sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis")
from embed_monitoring import OUTPUT_PATH, load_embeddings
from Manuscript_Analysis.functions.debris_head import load_head

#%%### SETTINGS ###

### Fine-tuned model (its own heads). None = use a linear head from train_debris_filter.py (MODEL_PATH / ROUND below)
FINETUNED_MODEL = r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis\finetuned_models\dinov2_multitask_ft2h2.pth"   # heads from train_heads.py on the ft2 backbone
FINETUNED_EMBEDDINGS_PATH = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\embeddings_dinov2_vitb14_reg_ft2"
FINETUNED_THRESHOLD = 0.085        # only for models without a saved debris_threshold (finetune_dinov2.py ft2: tuned to miss <= 5%)
RUN_NAME = "ft2h2"                 # used in the output folder, dataset and brain-run names (ft2 = the previous run: keep it)
### Every crop that passes the debris filter (p_organism > threshold) is kept. Models with a Debris class in the group
### head (ft3 and later) also mark the kept crops the group head classifies as Debris: column / field 'classified_debris'
### (filter on it in FiftyOne, and leave those crops out when counting organisms).

### Linear head (only used when FINETUNED_MODEL = None)
MODEL_PATH = r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis\Kristineberg\active_learning"
ROUND = None                       # None = the latest debris_filter_r*_head.pt in MODEL_PATH, or e.g. 4
THRESHOLD = None                   # None = the threshold saved with the head (or FINETUNED_THRESHOLD)

OUTPUT_ROOT = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915"
COPY_CROPS = True                  # copy the kept crops into OUT_FOLDER\<day>\
OVERWRITE_DATASET = False          # True = delete and rebuild the FiftyOne dataset if it exists
PCA_DIMS = 50
PIXEL_SIZE_MM = 91 / 4512          # field of view 91 mm over 4512 px (Jetson_monitoring/Monitor/config.py)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#%%### FUNCTIONS ###

def l2_normalize(x):
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def features(embeddings, size_mm2):
    """The same features as in train_debris_filter.py: the embeddings, optionally with log(size_mm2) as an extra feature"""
    X = embeddings.astype(np.float32)
    if saved_head["add_size_feature"]:
        X = np.hstack([X, np.log(np.maximum(size_mm2, 1e-4))[:, None].astype(np.float32)])
    return X

def score_day(data):
    """p_organism for every crop of one day, plus species label + confidence with the fine-tuned model (else None).
    Hierarchical models also fill `extra`: p_group, group_margin, unclear (train_heads.py models: margin < unclear_margin)."""
    extra.clear()
    size_mm2 = data["size_mm2"].astype(np.float64)
    if FINETUNED_MODEL is not None:
        ### The heads take the raw embedding (as the embedder outputs it, not L2-normalised) + the size the model was
        ### trained with: the object area from the file name (newer models) or the crop box area (ft1 and older)
        embedding = torch.tensor(data["embeddings"].astype(np.float32), device=device)
        model_size = data["object_area_mm2"] if size_input == "object_area" else size_mm2
        size = torch.tensor(np.nan_to_num(model_size, nan=1e-4), dtype=torch.float32, device=device)
        with torch.no_grad():
            out = model.forward_all(embedding, size)
        p_organism = torch.sigmoid(out["organism"]).cpu().numpy()
        if out["group"] is not None:
            ### Hierarchical: the group, then the species within it if confident enough (else the group name), with the
            ### thresholds saved in the model (per group + 'unspecified' + unclear margin for train_heads.py models)
            pred = predict_with_saved(out["group"], out["species"], saved_model)
            extra.update(p_group=pred["p_group"], group_margin=pred["margin"], unclear=pred["unclear"])
            return p_organism, pred["label"], pred["confidence"], group_classes[pred["group"]]
        species_p = torch.softmax(out["species"], dim=1)
        species_confidence, species_index = species_p.max(dim=1)
        return p_organism, species_classes[species_index.cpu().numpy()], species_confidence.cpu().numpy(), None
    X = features(l2_normalize(data["embeddings"]), size_mm2)   # linear head: no group / species
    X_scaled = (X - saved_head["scaler_mean"]) / saved_head["scaler_scale"]      # the same scaling as in training
    with torch.no_grad():
        p_organism = torch.sigmoid(head(torch.tensor(X_scaled, dtype=torch.float32)).squeeze(1)).numpy()
    return p_organism, None, None, None

#%%### LOAD THE MODEL ###

debris_group = None                    # name of the Debris class of the group head (fine-tuned models from ft3 on)
extra = {}                             # per day: p_group, group_margin, unclear (hierarchical models)
if FINETUNED_MODEL is not None:
    from Manuscript_Analysis.functions.dinov2_model import load_model, predict_with_saved
    model, saved_model = load_model(FINETUNED_MODEL, device)
    species_classes = np.array(saved_model["species_classes"])
    group_classes = np.array(saved_model.get("group_classes", []))
    debris_group = saved_model.get("debris_group")                            # None for ft2 and older (no Debris class)
    size_input = saved_model.get("settings", {}).get("SIZE_INPUT", "box")      # models before SIZE_INPUT: crop box area
    model_file, embeddings_path, run_label = FINETUNED_MODEL, FINETUNED_EMBEDDINGS_PATH, RUN_NAME
    if THRESHOLD is None:
        THRESHOLD = saved_model.get("debris_threshold", FINETUNED_THRESHOLD)   # train_heads.py saves its tuned threshold
    print(f"Fine-tuned model: {model_file} ({len(species_classes)} species"
          f"{', ' + str(len(saved_model['group_classes'])) + ' groups' if 'group_classes' in saved_model else ''}), "
          f"size input: {size_input}, threshold {THRESHOLD}")
    if debris_group:
        print(f"  the group head has a '{debris_group}' class: kept crops predicted as {debris_group} are marked classified_debris")
else:
    if ROUND is None:
        rounds = [int(os.path.basename(f).split("_r")[1].split("_")[0]) for f in glob.glob(os.path.join(MODEL_PATH, "debris_filter_r*_head.pt"))]
        ROUND = max(rounds)
    model_file = os.path.join(MODEL_PATH, f"debris_filter_r{ROUND}_head.pt")
    head, saved_head = load_head(model_file)   # linear or two-layer, whatever was saved
    if THRESHOLD is None:
        THRESHOLD = saved_head["threshold"]
    embeddings_path, run_label = OUTPUT_PATH, f"R{ROUND}"
    print(f"Head: {model_file}")
    print(f"  trained on {saved_head['n_organism']} organism / {saved_head['n_debris']} debris, threshold {THRESHOLD}")

OUT_FOLDER = os.path.join(OUTPUT_ROOT, f"Debris_filter_{run_label}")
DATASET_NAME = f"jellyscope_debris_filter_{run_label}"
os.makedirs(os.path.join(OUT_FOLDER, "scores"), exist_ok=True)
print(f"Output: {OUT_FOLDER}   FiftyOne dataset: {DATASET_NAME}")

### All days must be embedded: compare with the original embeddings (stop if the embedding run is not finished)
def day_files(path):
    return sorted(f[:-4] for f in os.listdir(os.path.join(path, "monitoring")) if f.endswith(".npz") and not f.endswith("_tmp.npz"))
days = day_files(embeddings_path)
missing_days = sorted(set(day_files(OUTPUT_PATH)) - set(days))
if missing_days:
    raise SystemExit(f"{len(missing_days)} days are not embedded yet in {embeddings_path} (e.g. {missing_days[:3]}): "
                     f"wait until embed_monitoring.py is finished.")

#%%### SCORE ALL CROPS, DAY BY DAY ###

kept = {"filepath": [], "original_filepath": [], "day": [], "p_organism": [], "group": [], "classified_debris": [],
        "species": [], "species_confidence": [], "p_group": [], "group_margin": [], "unclear": [],
        "size_mm2": [], "object_area_mm2": [], "width": [], "height": []}
kept_embeddings = []
n_total = 0
start_time = time.time()

for day in days:
    data = load_embeddings(output_path=embeddings_path, days=[day])
    p_organism, species, species_confidence, predicted_group = score_day(data)

    ### Scores of all crops of this day
    scores = dict(paths=data["paths"], p_organism=p_organism.astype(np.float32), model=model_file, threshold=THRESHOLD)
    if species is not None:
        scores.update(species=species, species_confidence=species_confidence.astype(np.float32))
    if predicted_group is not None:
        scores.update(group=predicted_group.astype(str))
    np.savez(os.path.join(OUT_FOLDER, "scores", f"{day}.npz"), **scores)

    ### The crops kept: everything past the debris filter. Marked: the ones the group head calls Debris (ft3 and later)
    keep = np.where(p_organism > THRESHOLD)[0]
    classified_debris = (predicted_group == debris_group) if debris_group else np.zeros(len(p_organism), dtype=bool)
    day_folder = os.path.join(OUT_FOLDER, day)
    os.makedirs(day_folder, exist_ok=True)
    for i in keep:
        original = str(data["paths"][i])
        copy = os.path.join(day_folder, os.path.basename(original))
        if COPY_CROPS and not os.path.exists(copy):
            shutil.copy2(original, copy)
        kept["filepath"].append(copy if COPY_CROPS else original)
        kept["original_filepath"].append(original)
        kept["day"].append(day)
        kept["p_organism"].append(float(p_organism[i]))
        kept["group"].append(str(predicted_group[i]) if predicted_group is not None else None)
        kept["classified_debris"].append(bool(classified_debris[i]))
        kept["species"].append(str(species[i]) if species is not None else None)
        kept["species_confidence"].append(float(species_confidence[i]) if species is not None else None)
        kept["p_group"].append(float(extra["p_group"][i]) if extra else None)
        kept["group_margin"].append(float(extra["group_margin"][i]) if extra else None)
        kept["unclear"].append(bool(extra["unclear"][i]) if extra else False)
        kept["size_mm2"].append(float(data["size_mm2"][i]))
        kept["object_area_mm2"].append(float(data["object_area_mm2"][i]))
        kept["width"].append(int(data["width"][i]))
        kept["height"].append(int(data["height"][i]))
    kept_embeddings.append(l2_normalize(data["embeddings"][keep]).astype(np.float16))   # L2-normalised for the UMAP / similarity
    n_total += len(p_organism)
    print(f"  {day}: {len(p_organism)} crops, kept {len(keep)} ({len(keep) / len(p_organism):.2%})"
          + (f", of which {int(classified_debris[keep].sum())} classified {debris_group}" if debris_group else "")
          + f"   ({(time.time() - start_time) / 60:.1f} min)")

kept_embeddings = np.concatenate(kept_embeddings)
kept_table = pd.DataFrame(kept)
kept_table.to_csv(os.path.join(OUT_FOLDER, "kept_crops.csv"), index=False)
np.savez(os.path.join(OUT_FOLDER, "kept_embeddings.npz"), filepaths=kept_table["filepath"].values.astype(str), embeddings=kept_embeddings)
print(f"\nKept {len(kept_table)} of {n_total} crops ({len(kept_table) / n_total:.2%}) with {run_label}, threshold {THRESHOLD}")
if debris_group:
    n_debris_kept = int(kept_table["classified_debris"].sum())
    print(f"  of which {n_debris_kept} ({n_debris_kept / max(len(kept_table), 1):.1%}) classified '{debris_group}' by the group head "
          f"(marked classified_debris; {len(kept_table) - n_debris_kept} organisms left)")
if kept_table["unclear"].any():
    print(f"  {int(kept_table['unclear'].sum())} kept crops are 'unclear' (group margin < {saved_model.get('unclear_margin')}): "
          f"marked, left out of the counts by plot_group_counts.py")
if FINETUNED_MODEL is not None:
    print("Predicted species of the kept crops:")
    print(kept_table["species"].value_counts().to_string())
print(f"Saved to {OUT_FOLDER}")

#%%### FIFTYONE DATASET OF THE KEPT CROPS ###

if DATASET_NAME in fo.list_datasets():
    if not OVERWRITE_DATASET:
        raise SystemExit(f"Dataset '{DATASET_NAME}' already exists (set OVERWRITE_DATASET = True to rebuild it)")
    fo.delete_dataset(DATASET_NAME)

dataset = fo.Dataset(DATASET_NAME)
dataset.persistent = True
dataset.info = {"debris_filter": run_label, "threshold": float(THRESHOLD), "model_file": model_file}
samples = []
for row in kept_table.itertuples():
    sample = fo.Sample(filepath=row.filepath, original_filepath=row.original_filepath, day=row.day,
                       p_organism=row.p_organism, size_mm2=row.size_mm2, object_area_mm2=row.object_area_mm2,
                       width=row.width, height=row.height,
                       width_mm=row.width * PIXEL_SIZE_MM, height_mm=row.height * PIXEL_SIZE_MM)
    if row.species is not None:
        sample["species_prediction"] = fo.Classification(label=row.species, confidence=row.species_confidence)
    if debris_group:
        sample["group_prediction"] = row.group
        sample["classified_debris"] = bool(row.classified_debris)
    sample["unclear"] = bool(row.unclear)          # group margin < unclear margin: left out of the counts
    samples.append(sample)
sample_ids = dataset.add_samples(samples)
dataset.save()
print(f"Created dataset '{DATASET_NAME}' with {len(dataset)} samples")

### File + Jetson metadata, and with the fine-tuned model: probabilities, ground truth, split and right / wrong per crop
from enrich_fiftyone_dataset import enrich
enrich(dataset, model_file=FINETUNED_MODEL, embeddings_path=embeddings_path)

### 2D UMAP for the Embeddings panel, and a similarity index for 'sort by similarity'
embeddings_pca = PCA(n_components=PCA_DIMS, random_state=42).fit_transform(kept_embeddings.astype(np.float32))
fob.compute_visualization(dataset.select(sample_ids, ordered=True), embeddings=embeddings_pca,
                          brain_key=f"{run_label.lower()}_pca{PCA_DIMS}_umap2d", method="umap", num_dims=2, seed=42)
fob.compute_similarity(dataset.select(sample_ids, ordered=True), embeddings=kept_embeddings.astype(np.float32),
                       brain_key=f"{run_label.lower()}_sim", backend="sklearn")
# Indexes on every field filtered in the App; without one, Query Performance mode only searches part of the dataset ("incomplete search")
for field in (["day", "tags", "p_organism", "size_mm2"]
              + (["species_prediction.label", "species_prediction.confidence"] if FINETUNED_MODEL is not None else [])
              + (["group_prediction", "classified_debris"] if debris_group else []) + ["unclear"]):
    dataset.create_index(field)
print("Done. Open it in the App: dataset menu at the top -> " + DATASET_NAME)

# %%
