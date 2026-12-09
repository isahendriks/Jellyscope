#%%### PACKAGES ###
"""
Links crops of the same individual in consecutive frames, so organisms that sit still (shrimp) or drift through the
window (jellyfish) are counted once per sighting instead of once per frame.

Rule: two kept crops are the same individual when
    - they are in CONSECUTIVE frames (frame counter + 1 and at most MAX_TIME_GAP_S apart; no frame may be skipped),
    - they have the same predicted species (when the CSV has a species column),
    - and EITHER they are near each other in the frame (centre shift <= MAX_SHIFT_MM) and similar (cosine similarity
      of the embeddings >= SIM_THRESHOLD_NEAR),
      OR (only when a crop has no position in crop_metadata) extremely similar (>= SIM_THRESHOLD).
Matching is one-to-one (each crop links to at most one crop in the next frame, most similar pairs first).
Chains of links form a track; every crop gets a track_id.

The positions come from the crop_metadata JSON files (one per crop, written by the Jetson pipeline): crop_x0/y0/x1/y1
in pixels of the 4512 x 4512 frame.

A frame is identified by date + time + frame counter (not the counter alone: the counter restarts when the pipeline
restarts, so the same counter value occurs on several days).

Input: the output folder of apply_debris_filter.py (kept_crops.csv + kept_embeddings.npz, same order).
Output:
    <RUN_FOLDER>\kept_crops_tracked.csv    kept_crops.csv + frame, time, position, track_id, track_length, first_in_track
    <RUN_FOLDER>\tracks.csv                one row per track (start, end, number of crops, species, distance moved, ...)
    <RUN_FOLDER>\track_*.png               plots to check the thresholds
    FiftyOne dataset: fields track_id, track_length, first_in_track (filter first_in_track = True to count individuals)

Run with the root environment (fiftyone 1.22.1, no torch needed).
"""
import os
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import fiftyone as fo

#%%### SETTINGS ###

RUN = "ft2h2"
RUN_FOLDER = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\Debris_filter_" + RUN
DATASET_NAME = r"jellyscope_debris_filter_" + RUN   # FiftyOne dataset made by apply_debris_filter.py (None = don't write)
METADATA_ROOT = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\raw\crops_metadata"

PIXEL_SIZE_MM = 91 / 4512          # field of view 91 mm over 4512 px (Jetson_monitoring/Monitor/config.py)
MAX_TIME_GAP_S = 4.5               # consecutive frames are 2 s (before 30 Aug) or 3 s (after) apart; guards against a
                                   # counter restart making two unrelated frames look consecutive
REQUIRE_SAME_SPECIES = True        # only link crops with the same predicted species (if the CSV has a species column)

### Near + similar (crops with a position)
MAX_SHIFT_MM = None                # largest centre shift between consecutive frames; None = automatic: SHIFT_PERCENTILE
SHIFT_PERCENTILE = 99              # of the shifts of confident pairs (similarity >= SIM_THRESHOLD, any distance)
SIM_THRESHOLD_NEAR = 0.62          # similarity needed for crops that are near each other; None = automatic (ft1 run:
                                   # 0.557 -- checked by eye in track_examples.png: ~0.70+ always the same individual,
                                   # ~0.60 mostly, ~0.50 mostly not, so set to 0.62)
RANDOM_PERCENTILE_NEAR = 90        # this percentile of the similarity of random pairs (a random pair is this similar
                                   # 1 time in 10 -- enough, because being nearby in the next frame is strong evidence)
### Only similar (crops without a position, and to estimate MAX_SHIFT_MM)
SIM_THRESHOLD = None               # None = automatic: RANDOM_PERCENTILE of random pairs (ft1 run: 0.767, checked by eye)
RANDOM_PERCENTILE = 99

N_EXAMPLES = 8                     # example pairs per level in track_examples.png
WRITE_TO_DATASET = True

rng = np.random.default_rng(0)

#%%### LOAD THE KEPT CROPS AND THEIR EMBEDDINGS ###

crops = pd.read_csv(os.path.join(RUN_FOLDER, "kept_crops.csv"))
saved = np.load(os.path.join(RUN_FOLDER, "kept_embeddings.npz"), allow_pickle=True)   # older files saved paths as objects
if not (crops["filepath"].values == saved["filepaths"].astype(str)).all():
    raise SystemExit("kept_crops.csv and kept_embeddings.npz are not in the same order")
X = saved["embeddings"].astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)

### Frame and time from the file name: frame_<YYYYMMDD>_<HHMMSS>_<frame counter>_crop_<NNN>_area_<mm2>.png
parts = crops["filepath"].str.extract(r"(frame_(\d{8})_(\d{6})_(\d+))_crop_(\d+)_area_([\d.]+)\.png$")
crops["frame_name"] = parts[0]                                    # unique per frame (the counter alone is not)
crops["counter"] = parts[3].astype(np.int64)
crops["time"] = pd.to_datetime(parts[1] + parts[2], format="%Y%m%d%H%M%S")
crops["object_area_mm2"] = parts[5].astype(float)
has_species = "species" in crops.columns and crops["species"].notna().any()
species = crops["species"].to_numpy(dtype=str) if has_species else None   # numpy, not a pandas string array
print(f"{len(crops)} kept crops in {crops['frame_name'].nunique()} frames"
      + (", with species predictions" if has_species else ", no species predictions"))

#%%### POSITIONS FROM crop_metadata ###
### The JSON day folders do not always match the date in the crop name, so find each file by name in all day folders.

json_path = {}
for day_folder in os.scandir(METADATA_ROOT):
    if day_folder.is_dir() and not day_folder.name.startswith("_"):
        for entry in os.scandir(day_folder.path):
            if entry.name.endswith(".json"):
                json_path[entry.name[:-5]] = entry.path
centre_x, centre_y, box_size = (np.full(len(crops), np.nan) for _ in range(3))
for i, path in enumerate(crops["filepath"]):
    stem = os.path.basename(path)[:-4]
    if stem in json_path:
        with open(json_path[stem]) as f:
            m = json.load(f)
        centre_x[i] = (m["crop_x0"] + m["crop_x1"]) / 2 * PIXEL_SIZE_MM
        centre_y[i] = (m["crop_y0"] + m["crop_y1"]) / 2 * PIXEL_SIZE_MM
        box_size[i] = max(m["crop_x1"] - m["crop_x0"], m["crop_y1"] - m["crop_y0"]) * PIXEL_SIZE_MM
crops["centre_x_mm"], crops["centre_y_mm"], crops["box_mm"] = centre_x, centre_y, box_size
has_position = ~np.isnan(centre_x)
print(f"Positions found for {has_position.sum()} of {len(crops)} kept crops ({len(json_path)} metadata files)")

#%%### CONSECUTIVE FRAMES ###

frames = crops.groupby("frame_name").agg(counter=("counter", "first"), time=("time", "first")).sort_values("time")
rows_of_frame = crops.groupby("frame_name").indices                 # frame name -> row numbers
frame_names, counters, times = frames.index.values, frames["counter"].values, frames["time"].values
next_frame = {}                                                     # frame name -> the next frame (counter + 1), if it has kept crops
for k in range(len(frame_names) - 1):
    j = k + 1
    while j < len(frame_names) and (times[j] - times[k]) / np.timedelta64(1, "s") <= MAX_TIME_GAP_S:
        if counters[j] == counters[k] + 1:
            next_frame[frame_names[k]] = frame_names[j]
            break
        j += 1
print(f"{len(next_frame)} frames have kept crops in the next frame too")

#%%### THRESHOLDS ###

### Similarity of random pairs of kept crops (from different frames)
a, b = rng.choice(len(X), 50000), rng.choice(len(X), 50000)
different = crops["frame_name"].values[a] != crops["frame_name"].values[b]
random_similarity = (X[a[different]] * X[b[different]]).sum(1)
if SIM_THRESHOLD is None:
    SIM_THRESHOLD = float(np.percentile(random_similarity, RANDOM_PERCENTILE))
near_source = "set by hand"
if SIM_THRESHOLD_NEAR is None:
    SIM_THRESHOLD_NEAR = float(np.percentile(random_similarity, RANDOM_PERCENTILE_NEAR))
    near_source = f"{RANDOM_PERCENTILE_NEAR}th percentile of random pairs"

### All candidate pairs in consecutive frames (same species), with similarity and centre shift
pairs = []                                                          # (similarity, shift in mm, crop, crop in next frame)
for frame, later_frame in next_frame.items():
    rows, later = rows_of_frame[frame], rows_of_frame[later_frame]
    similarity = X[rows] @ X[later].T
    shift = np.hypot(centre_x[rows][:, None] - centre_x[later][None, :], centre_y[rows][:, None] - centre_y[later][None, :])
    for i in range(len(rows)):
        for j in range(len(later)):
            if REQUIRE_SAME_SPECIES and has_species and species[rows[i]] != species[later[j]]:
                continue
            pairs.append((similarity[i, j], shift[i, j], rows[i], later[j]))
pairs = np.array(pairs, dtype=[("sim", "f4"), ("shift", "f4"), ("row", "i8"), ("later", "i8")])

### Shift of confident pairs (similar enough on their own): how far does one individual move in one frame?
confident = pairs[(pairs["sim"] >= SIM_THRESHOLD) & ~np.isnan(pairs["shift"])]
if MAX_SHIFT_MM is None:
    MAX_SHIFT_MM = float(np.percentile(confident["shift"], SHIFT_PERCENTILE))
print(f"SIM_THRESHOLD = {SIM_THRESHOLD:.3f} (similar only, {RANDOM_PERCENTILE}th percentile of random pairs)")
print(f"SIM_THRESHOLD_NEAR = {SIM_THRESHOLD_NEAR:.3f} (near + similar, {near_source}; "
      f"{RANDOM_PERCENTILE_NEAR}th percentile of random pairs = {np.percentile(random_similarity, RANDOM_PERCENTILE_NEAR):.3f})")
print(f"MAX_SHIFT_MM = {MAX_SHIFT_MM:.1f} mm ({SHIFT_PERCENTILE}th percentile of the shift of {len(confident)} confident pairs; "
      f"median {np.median(confident['shift']):.1f} mm; field of view {4512 * PIXEL_SIZE_MM:.0f} mm)")

#%%### LINK CROPS IN CONSECUTIVE FRAMES ###

near = pairs["shift"] <= MAX_SHIFT_MM                               # NaN (no position) -> False
no_position = np.isnan(pairs["shift"])
allowed = (near & (pairs["sim"] >= SIM_THRESHOLD_NEAR)) | (no_position & (pairs["sim"] >= SIM_THRESHOLD))
candidates = pairs[allowed]
candidates = candidates[np.argsort(-candidates["sim"])]             # one-to-one, most similar pairs first

next_crop = np.full(len(crops), -1)
linked_to = np.zeros(len(crops), bool)
for s, shift, row, later in candidates:
    if next_crop[row] == -1 and not linked_to[later]:
        next_crop[row] = later
        linked_to[later] = True
n_links = int((next_crop >= 0).sum())

### Tracks: follow the links in time order; a crop nobody links to starts a new track
track_id = np.full(len(crops), -1)
n_tracks = 0
for frame in frames.index:
    for row in rows_of_frame[frame]:
        if track_id[row] == -1:
            track_id[row] = n_tracks
            n_tracks += 1
        if next_crop[row] != -1:
            track_id[next_crop[row]] = track_id[row]
crops["track_id"] = track_id
crops["track_length"] = crops.groupby("track_id")["track_id"].transform("size")
first_row = crops.sort_values(["time", "frame_name", "filepath"]).drop_duplicates("track_id").index
crops["first_in_track"] = crops.index.isin(first_row)

n_by_position = int(((next_crop >= 0) & has_position).sum())
print(f"\n{n_links} links ({n_by_position} near + similar, {n_links - n_by_position} similar only, no position) "
      f"-> {n_tracks} tracks for {len(crops)} crops ({len(crops) / n_tracks:.2f} crops per track on average)")
print(f"Longest track: {crops['track_length'].max()} crops")

#%%### CHECK: shift and similarity ###

fig, (ax_shift, ax_sim) = plt.subplots(1, 2, figsize=(13, 4))
bins = np.linspace(0, min(np.nanmax(pairs["shift"]), 91), 90)
ax_shift.hist(confident["shift"], bins=bins, alpha=0.6, density=True, label=f"confident pairs (sim >= {SIM_THRESHOLD:.2f})")
ax_shift.hist(pairs["shift"][~np.isnan(pairs["shift"])], bins=bins, alpha=0.4, density=True, label="all pairs in consecutive frames")
ax_shift.axvline(MAX_SHIFT_MM, color="black", linestyle="--", label=f"MAX_SHIFT_MM {MAX_SHIFT_MM:.1f}")
ax_shift.set_xlabel("centre shift to the next frame (mm)"); ax_shift.set_ylabel("density"); ax_shift.legend()
bins = np.linspace(random_similarity.min(), 1, 80)
ax_sim.hist(random_similarity, bins=bins, density=True, alpha=0.5, label="random pairs of kept crops")
ax_sim.hist(pairs["sim"][near], bins=bins, density=True, alpha=0.5, label=f"pairs within {MAX_SHIFT_MM:.0f} mm in the next frame")
ax_sim.axvline(SIM_THRESHOLD_NEAR, color="black", linestyle="--", label=f"SIM_THRESHOLD_NEAR {SIM_THRESHOLD_NEAR:.2f}")
ax_sim.axvline(SIM_THRESHOLD, color="grey", linestyle=":", label=f"SIM_THRESHOLD {SIM_THRESHOLD:.2f}")
ax_sim.set_xlabel("cosine similarity"); ax_sim.legend()
fig.tight_layout()
fig.savefig(os.path.join(RUN_FOLDER, "track_similarity.png"), dpi=200)
plt.show()

#%%### CHECK: example pairs NEAR each other, at several similarity levels ###
### Choose SIM_THRESHOLD_NEAR as the lowest level where nearby pairs are still (nearly) always the same individual.

SHOW_LEVELS = [0.80, 0.70, 0.60, 0.50, 0.40, 0.30]
fig, axes = plt.subplots(2 * len(SHOW_LEVELS), N_EXAMPLES, figsize=(1.6 * N_EXAMPLES, 3.3 * len(SHOW_LEVELS)), squeeze=False)
for ax in axes.ravel():
    ax.axis("off")
for block, level in enumerate(SHOW_LEVELS):
    at_level = pairs[near & (np.abs(pairs["sim"] - level) < 0.02)]
    picked = at_level[rng.choice(len(at_level), size=min(N_EXAMPLES, len(at_level)), replace=False)] if len(at_level) else []
    for column, (s, shift, row, later) in enumerate(picked):
        for k, r in enumerate([row, later]):
            ax = axes[2 * block + k, column]
            ax.imshow(Image.open(crops["filepath"][r]).convert("RGB"))
            label = f"sim {s:.2f}, {shift:.0f} mm" if k == 0 else "frame +1"
            if has_species:
                label += f"\n{species[r]}"
            ax.set_title(label, fontsize=7)
    axes[2 * block, 0].text(-0.15, 0.5, f"~{level:.2f}", transform=axes[2 * block, 0].transAxes,
                            fontsize=14, fontweight="bold", ha="right", va="center")
fig.suptitle(f"Crop + a crop within {MAX_SHIFT_MM:.0f} mm in the next frame, at several similarity levels "
             f"(SIM_THRESHOLD_NEAR = {SIM_THRESHOLD_NEAR:.2f})")
fig.tight_layout()
fig.savefig(os.path.join(RUN_FOLDER, "track_examples.png"), dpi=150)
plt.show()

#%%### SUMMARY PER TRACK, AND COUNTS: crops vs individuals ###

ordered = crops.sort_values("time")
tracks = ordered.groupby("track_id").agg(
    start=("time", "first"), end=("time", "last"), n_crops=("filepath", "size"), day=("day", "first"),
    mean_p_organism=("p_organism", "mean"), first_crop=("filepath", "first"),
    start_x_mm=("centre_x_mm", "first"), start_y_mm=("centre_y_mm", "first"),
    end_x_mm=("centre_x_mm", "last"), end_y_mm=("centre_y_mm", "last"))
if has_species:
    tracks["species"] = crops.groupby("track_id")["species"].agg(lambda s: s.value_counts().index[0])
tracks["duration_s"] = (tracks["end"] - tracks["start"]).dt.total_seconds()
tracks["distance_mm"] = np.hypot(tracks["end_x_mm"] - tracks["start_x_mm"], tracks["end_y_mm"] - tracks["start_y_mm"])
tracks.to_csv(os.path.join(RUN_FOLDER, "tracks.csv"))
crops.to_csv(os.path.join(RUN_FOLDER, "kept_crops_tracked.csv"), index=False)

if has_species:
    counts = pd.DataFrame({"crops": crops["species"].value_counts(), "individuals": tracks["species"].value_counts()})
    counts["crops per individual"] = (counts["crops"] / counts["individuals"]).round(2)
    print("\nCounts per species: crops vs individuals (tracks)")
    print(counts.sort_values("crops", ascending=False).to_string())
print(f"\nSaved {os.path.join(RUN_FOLDER, 'kept_crops_tracked.csv')} and tracks.csv")

#%%### WRITE THE TRACKS TO THE FIFTYONE DATASET ###

if WRITE_TO_DATASET and DATASET_NAME is not None:
    dataset = fo.load_dataset(DATASET_NAME)
    by_path = crops.set_index("filepath")
    paths = dataset.values("filepath")
    if not set(paths) <= set(by_path.index):
        raise SystemExit("Some samples in the dataset are not in kept_crops.csv -- is this the right RUN_FOLDER?")
    dataset.set_values("track_id", [int(by_path.at[p, "track_id"]) for p in paths])
    dataset.set_values("track_length", [int(by_path.at[p, "track_length"]) for p in paths])
    dataset.set_values("first_in_track", [bool(by_path.at[p, "first_in_track"]) for p in paths])
    dataset.set_values("centre_x_mm", [None if np.isnan(by_path.at[p, "centre_x_mm"]) else float(by_path.at[p, "centre_x_mm"]) for p in paths])
    dataset.set_values("centre_y_mm", [None if np.isnan(by_path.at[p, "centre_y_mm"]) else float(by_path.at[p, "centre_y_mm"]) for p in paths])
    if "track_id" not in dataset.list_indexes():
        dataset.create_index("track_id")
    print(f"Wrote track_id, track_length, first_in_track and the positions to '{DATASET_NAME}'. "
          f"In the App: sort by track_id to see a track; first_in_track = True to see each individual once.")

# %%
