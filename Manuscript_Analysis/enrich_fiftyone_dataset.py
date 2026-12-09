#%%### PACKAGES ###
"""
Adds information to the FiftyOne dataset of the kept crops (made by apply_debris_filter.py), in place: the tags you
added in the App are kept. Run it for an existing dataset, or let apply_debris_filter.py call enrich() for a new one.

Fields added (all can be filtered on in the App sidebar, in the groups named below):
  File       metadata                      width / height / size in bytes / type of the crop file
  'jetson    timestamp                     time the frame was taken (UTC)
  metadata'  frame_name, frame_id, crop_id the frame the crop comes from
             crop_x0, crop_y0, crop_x1,    position of the crop in the frame (px)
               crop_y1
             region_size_mm2, peak_val,    segmentation: object area, peak / mean of the segmentation score
               mean_val
             jetson_prediction             label + confidence of the classifier on the Jetson
  'model     prediction                    final label: the group, or the species if p(species | group) is high enough;
  predic-                                  confidence = p(group), times p(species | group) if a species is given
  tion'      group_prediction              most likely group, confidence = p(group)
             second_group, group_margin    runner-up group and p(best) - p(second): small margin = model in doubt
             species_prediction            most likely species WITHIN the predicted group, confidence = p(species | group)
                                           (also when below the threshold; empty for groups without species)
             p_organism                    (already there) debris filter
  'size'     object_area_mm2               (already there) segmented object area = the size the classifier gets
             size_mm2, width, height,      (already there) crop box area (mm2) and crop size (px, and in mm)
             width_mm, height_mm
  'manual    manual_label                  your tag from the label datasets (ft1 species tags, v1 Observation / Debris),
  labels'                                  at the deepest known level: the species, else the group, else the raw tag.
                                           merge_labels.py overwrites these with the ft1 + ft2 + newer labels merged
             manual_group                  the group of that tag
             manual_organism               True = organism, False = debris
             manual_level, manual_source, audit   (merge_labels.py only)
             split                         'train' / 'val' / 'test' if the model was trained / validated / tested on it
             group_correct                 predicted group == manual group
             label_correct                 species known: predicted label == species; else predicted group == manual group
           Only crops with a tag get these. Crops with split = 'train' or 'val' were seen in training, so they are
           mostly right: judge the model on split = 'test' (or untagged crops).

The App sidebar shows only the fields in the dataset's sidebar groups (once a layout is saved), so set_sidebar()
puts the new fields into their own groups.
Track fields (track_id, ...): run track_duplicates.py with RUN_FOLDER / DATASET_NAME of this run.
Needs torch AND fiftyone 1.22.1 (the Pipeline_development .venv).
"""
import os
import sys
import json
import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import fiftyone as fo

sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope")
sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis")

#%%### SETTINGS ###

DATASET_NAME = "jellyscope_debris_filter_ft2"
MODEL_FILE = r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis\finetuned_models\dinov2_multitask_ft2.pth"
EMBEDDINGS_PATH = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\embeddings_dinov2_vitb14_reg_ft2"
METADATA_ROOT = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\raw\crops_metadata"   # <day>\<crop>.json

ADD_FILE_METADATA = True
ADD_JETSON_METADATA = True
ADD_PREDICTIONS = True             # needs MODEL_FILE + EMBEDDINGS_PATH (the embeddings that model made)
ADD_GROUND_TRUTH = True            # needs MODEL_FILE (taxonomy, splits) and the label datasets it was trained on

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#%%### FILE METADATA ###

def add_file_metadata(dataset):
    dataset.compute_metadata(num_workers=8)
    print(f"File metadata: {dataset.exists('metadata').count()} of {len(dataset)} crops")

#%%### JETSON METADATA (crop_metadata JSON) ###

def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None

def add_jetson_metadata(dataset, metadata_root=METADATA_ROOT):
    paths = dataset.values("original_filepath")
    days = dataset.values("day")
    json_paths = [os.path.join(metadata_root, str(d), os.path.splitext(os.path.basename(p))[0] + ".json")
                  for p, d in zip(paths, days)]
    with ThreadPoolExecutor(16) as pool:
        records = list(pool.map(read_json, json_paths))
    get = lambda key, cast=float: [cast(r[key]) if r is not None and r.get(key) is not None else None for r in records]
    dataset.set_values("timestamp", [datetime.datetime.fromtimestamp(r["source_timestamp_unix"], datetime.timezone.utc)
                                     .replace(tzinfo=None) if r and r.get("source_timestamp_unix") else None for r in records])
    dataset.set_values("frame_name", get("image_name", str))
    dataset.set_values("frame_id", get("source_frame_id", int))
    dataset.set_values("crop_id", get("crop_id", int))
    for key in ["crop_x0", "crop_y0", "crop_x1", "crop_y1"]:
        dataset.set_values(key, get(key, int))
    for key in ["region_size_mm2", "peak_val", "mean_val"]:
        dataset.set_values(key, get(key))
    dataset.set_values("jetson_prediction", [fo.Classification(label=r["class_label"], confidence=float(r["class_confidence"]))
                                             if r and r.get("class_label") else None for r in records])
    found = sum(r is not None for r in records)
    print(f"Jetson metadata: found for {found} of {len(records)} crops"
          + (f" (missing e.g. {next(p for p, r in zip(json_paths, records) if r is None)})" if found < len(records) else ""))

#%%### MODEL PREDICTIONS WITH PROBABILITIES ###

def replace_field(dataset, name):
    """Deletes a field first, so it can get a different type (group_prediction was a plain string before)."""
    if name in dataset.get_field_schema():
        dataset.delete_sample_field(name)

def add_predictions(dataset, model_file=MODEL_FILE, embeddings_path=EMBEDDINGS_PATH):
    from Manuscript_Analysis.functions.dinov2_model import load_model, predict_with_saved
    from embed_monitoring import load_embeddings
    model, saved = load_model(model_file, device)
    if "group_classes" not in saved:
        raise SystemExit(f"{model_file} has no group head (ft1 and older): nothing to add")
    group_classes, species_classes = np.array(saved["group_classes"]), np.array(saved["species_classes"])
    species_group = np.asarray(saved["species_group"])
    settings = saved.get("settings", {})
    size_input = settings.get("SIZE_INPUT", "box")

    paths = dataset.values("original_filepath")
    position = {p: i for i, p in enumerate(paths)}
    n = len(paths)
    out = dict(label=[None] * n, confidence=[None] * n, group=[None] * n, p_group=[None] * n, second=[None] * n,
               margin=[None] * n, species=[None] * n, p_species=[None] * n, unclear=[None] * n)
    for day in sorted(set(dataset.values("day"))):
        data = load_embeddings(output_path=embeddings_path, days=[day])
        rows = np.array([i for i, p in enumerate(data["paths"]) if str(p) in position])
        if len(rows) == 0:
            continue
        size = data["object_area_mm2"][rows] if size_input == "object_area" else data["size_mm2"][rows]
        with torch.no_grad():
            heads = model.forward_all(torch.tensor(data["embeddings"][rows].astype(np.float32), device=device),
                                      torch.tensor(np.nan_to_num(size, nan=1e-4), dtype=torch.float32, device=device))
        pred = predict_with_saved(heads["group"], heads["species"], saved)   # per-group thresholds / unclear (train_heads.py)
        p_groups = torch.softmax(heads["group"].float(), dim=1).cpu().numpy()
        top2 = np.argsort(-p_groups, axis=1)[:, :2]
        ### Best species within the predicted group, also below the threshold (hierarchical_predict hides those)
        allowed = species_group[None, :] == pred["group"][:, None]
        species_logits = heads["species"].float().cpu().numpy()
        best_species = np.where(allowed, species_logits, -np.inf).argmax(1)
        for j, row in enumerate(rows):
            i = position[str(data["paths"][row])]
            out["label"][i], out["confidence"][i] = str(pred["label"][j]), float(pred["confidence"][j])
            out["group"][i], out["p_group"][i] = str(group_classes[pred["group"][j]]), float(pred["p_group"][j])
            out["second"][i] = str(group_classes[top2[j, 1]])
            out["margin"][i] = float(p_groups[j, top2[j, 0]] - p_groups[j, top2[j, 1]])
            out["unclear"][i] = bool(pred["unclear"][j])
            if allowed[j].any():
                out["species"][i], out["p_species"][i] = str(species_classes[best_species[j]]), float(pred["p_species"][j])
    classification = lambda labels, conf: [fo.Classification(label=l, confidence=c) if l is not None else None
                                           for l, c in zip(labels, conf)]
    for name in ["prediction", "group_prediction", "species_prediction"]:
        replace_field(dataset, name)
    dataset.set_values("prediction", classification(out["label"], out["confidence"]))
    dataset.set_values("group_prediction", classification(out["group"], out["p_group"]))
    dataset.set_values("species_prediction", classification(out["species"], out["p_species"]))
    dataset.set_values("second_group", out["second"])
    dataset.set_values("group_margin", out["margin"])
    dataset.set_values("unclear", out["unclear"])
    if saved.get("debris_group"):
        dataset.set_values("classified_debris", [g == saved["debris_group"] if g is not None else None for g in out["group"]])
    print(f"Predictions: {sum(l is not None for l in out['label'])} of {n} crops (no embedding for the rest)")
    return saved

#%%### GROUND TRUTH, SPLIT AND RIGHT / WRONG PER CROP ###

def add_ground_truth(dataset, saved):
    s = saved.get("settings", {})
    v1_name, ft1_name = s.get("V1_DATASET", "jellyscope_debris_filter_v1"), s.get("FT1_DATASET", "jellyscope_debris_filter_ft1")
    organism_tag, debris_tag = s.get("ORGANISM_TAG", "Observation"), s.get("DEBRIS_TAG", "Debris")
    test_tag, debris_prefix, tbd_prefix = s.get("TEST_TAG", "test"), s.get("FT1_DEBRIS_PREFIX", "debris"), s.get("FT1_TBD_PREFIX", "tbd")
    rename, parents = s.get("FT1_RENAME_TAGS", {}), s.get("PARENT_TAGS", {})
    debris_group = saved.get("debris_group")
    group_classes, species_classes = set(saved["group_classes"]), set(saved["species_classes"])
    species_to_group = {sp: g for g, members in s.get("TAXONOMY", {}).items() for sp in members}

    ### Tags and sample ids of the label datasets, by raw crop path (= original_filepath here)
    v1, ft1 = fo.load_dataset(v1_name), fo.load_dataset(ft1_name)
    v1_tags = dict(zip(v1.values("filepath"), v1.values("tags")))
    ft1_tags = dict(zip(ft1.values("original_filepath"), ft1.values("tags")))
    path_of_id = {f"v1:{i}": p for i, p in zip(v1.values("id"), v1.values("filepath"))}
    path_of_id.update({f"ft1:{i}": p for i, p in zip(ft1.values("id"), ft1.values("original_filepath"))})
    split_of = {}
    for split in ["train", "val", "test"]:
        for sample_id in saved.get(f"{split}_ids", []):
            if str(sample_id) in path_of_id:
                split_of[path_of_id[str(sample_id)]] = split
        for path in saved.get(f"{split}_paths", []):              # train_heads.py models save the crop paths
            split_of[str(path)] = split

    def truth(path):
        """(label, group, organism) from the tags of one crop; None where unknown."""
        tags = [rename.get(t, t) for t in ft1_tags.get(path, []) if t != test_tag]
        debris = [t for t in tags if t.lower().startswith(debris_prefix)]
        organisms = [t for t in tags if not t.lower().startswith(debris_prefix) and not t.lower().startswith(tbd_prefix)]
        tbd = [t for t in tags if t.lower().startswith(tbd_prefix) and t.strip().lower() != tbd_prefix]
        if organisms and debris:
            return None, None, None                                   # conflicting tags
        if organisms:
            groups = {parents.get(t) or species_to_group.get(t) or t for t in organisms}
            if len(groups) > 1:
                return None, None, True
            g = groups.pop()
            if len(set(organisms)) == 1 and organisms[0] in species_classes:
                return organisms[0], g, True
            return (g if len(set(organisms)) > 1 else organisms[0]), g, True
        if debris:
            species = debris[0] if len(set(debris)) == 1 and debris[0] in species_classes else None
            return species or debris_group or debris[0], debris_group, False
        if tbd:
            return tbd[0], None, True                                  # organism, waits for a taxonomist
        v1t = v1_tags.get(path, [])
        if organism_tag in v1t:
            return None, None, True
        if debris_tag in v1t:
            return debris_group, debris_group, False
        return None, None, None

    paths = dataset.values("original_filepath")
    labels = [truth(p) for p in paths]
    predicted = dataset.values("prediction.label")
    predicted_group = dataset.values("group_prediction.label")
    gt_label = [l for l, _, _ in labels]
    gt_group = [g for _, g, _ in labels]
    gt_organism = [o for _, _, o in labels]
    group_ok = [None if g not in group_classes or pg is None else pg == g for g, pg in zip(gt_group, predicted_group)]
    label_ok = [None if ok is None else (p == l if l in species_classes else ok)
                for l, ok, p in zip(gt_label, group_ok, predicted)]
    for name in ["manual_label", "manual_group", "ground_truth", "ground_truth_group", "ground_truth_organism",
                 "organism_correct"]:
        replace_field(dataset, name)                                     # (ground_truth*: the older names)
    dataset.set_values("manual_label", [fo.Classification(label=l) if l else None for l in gt_label])
    dataset.set_values("manual_group", [g if g else None for g in gt_group])
    dataset.set_values("manual_organism", gt_organism)
    dataset.set_values("split", [split_of.get(p) for p in paths])
    dataset.set_values("group_correct", group_ok)
    dataset.set_values("label_correct", label_ok)

    ### Summary
    split = np.array([split_of.get(p) for p in paths], dtype=object)
    print(f"Manual labels (ft1 / v1 tags; merge_labels.py adds all): {sum(l is not None for l in gt_label)} crops with a label, "
          f"{sum(o is not None for o in gt_organism)} with organism / debris")
    for name in ["train", "val", "test", None]:
        m = split == name
        ok = [x for x, keep in zip(label_ok, m) if keep and x is not None]
        gok = [x for x, keep in zip(group_ok, m) if keep and x is not None]
        if ok:
            print(f"  split {str(name or 'not used'):<9} {len(ok):>5} crops: label right {np.mean(ok):.3f}, group right {np.mean(gok):.3f}")

#%%### SIDEBAR GROUPS IN THE APP ###

SIDEBAR = {
    "model prediction": ["prediction", "group_prediction", "species_prediction", "second_group", "group_margin", "unclear",
                         "p_organism", "classified_debris"],
    "size": ["object_area_mm2", "size_mm2", "width_mm", "height_mm", "width", "height"],
             # object_area_mm2 = the classifier's size input (SIZE_INPUT "object_area"); size_mm2 = crop box area;
             # width / height = crop box in px, width_mm / height_mm the same in mm
    "manual labels": ["manual_label", "manual_group", "manual_level", "manual_source", "manual_organism", "audit",
                      "split", "label_correct", "group_correct"],
    "jetson metadata": ["timestamp", "frame_name", "frame_id", "crop_id", "crop_x0", "crop_y0", "crop_x1", "crop_y1",
                        "region_size_mm2", "peak_val", "mean_val", "jetson_prediction"],
    "track": ["track_id", "track_length", "first_in_track", "centre_x_mm", "centre_y_mm"],
    "novelty": ["novel", "novelty", "track_novelty", "novelty_nearest", "novelty_reference", "hydrozoa_similarity"],   # novelty_detection.py
}

def set_sidebar(dataset):
    """Once a sidebar layout is saved, the App shows only the fields listed in it: put the new fields in their own
    groups (model prediction first, expanded) and every other field in the default groups."""
    schema = dataset.get_field_schema()
    used = set()
    groups = [fo.SidebarGroupDocument(name="tags")]
    for name, fields in SIDEBAR.items():
        present = [f for f in fields if f in schema]
        if present:
            groups.append(fo.SidebarGroupDocument(name=name, paths=present, expanded=(name == "model prediction")))
            used |= set(present)
    groups.append(fo.SidebarGroupDocument(name="metadata", paths=[f"metadata.{k}" for k in
                                          ["size_bytes", "mime_type", "width", "height", "num_channels"]]))
    groups.append(fo.SidebarGroupDocument(name="labels"))
    groups.append(fo.SidebarGroupDocument(name="primitives", expanded=False,
                                          paths=[f for f in schema if f not in used and f not in ("tags", "metadata")]))
    dataset.app_config.sidebar_groups = groups
    dataset.save()
    print("Sidebar groups: " + ", ".join(g.name for g in groups))

#%%### ALL ###

def enrich(dataset, model_file=MODEL_FILE, embeddings_path=EMBEDDINGS_PATH, file_metadata=True, jetson_metadata=True,
           predictions=True, ground_truth=True):
    if file_metadata:
        add_file_metadata(dataset)
    if jetson_metadata:
        add_jetson_metadata(dataset)
    saved = add_predictions(dataset, model_file, embeddings_path) if predictions and model_file else None
    if ground_truth and saved is not None:
        add_ground_truth(dataset, saved)
    ### Indexes, so filtering in the App searches the whole dataset (Query Performance mode)
    schema = dataset.get_field_schema()
    for field in ["timestamp", "frame_name", "region_size_mm2", "object_area_mm2", "jetson_prediction.label", "jetson_prediction.confidence",
                  "prediction.label", "prediction.confidence", "group_prediction.label", "group_prediction.confidence",
                  "species_prediction.label", "species_prediction.confidence", "group_margin", "second_group",
                  "manual_label.label", "manual_group", "manual_organism", "split", "group_correct", "label_correct",
                  "classified_debris", "unclear"]:
        if field.split(".")[0] in schema:
            dataset.create_index(field)
    set_sidebar(dataset)
    print(f"Done: '{dataset.name}' -- reload the App (F5) to see the new fields")

if __name__ == "__main__":
    enrich(fo.load_dataset(DATASET_NAME), file_metadata=ADD_FILE_METADATA, jetson_metadata=ADD_JETSON_METADATA,
           predictions=ADD_PREDICTIONS, ground_truth=ADD_GROUND_TRUTH)

# %%
