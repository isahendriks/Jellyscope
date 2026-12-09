#%%### PACKAGES ###
"""
How much of the volume is measured, assesed in three ways:

    1. Full frames (one every 30 min, raw\\full_frames\\<day>\\*.png, 4512 x 4512 px):
       percentage of the pixels brighter than BRIGHT_THRESHOLD = the true coverage, everything in view.
    2. Crops (every frame, 2-3 s): the summed segmented area of the crops the debris filter calls debris,
       as a percentage of the field of view. A lower bound: the Jetson pipeline saves at most 5 crops per frame.
    3. The blind (flat) part of the window: the share of the full frame that is flat (no signal, subtracted stationary material).

Plots both over time in one figure, and compares them on the same frames (the full frames have the same names as
the crops' frames), to see whether the two measures overlap.

Input: the full frames, and the scores of all crops from apply_debris_filter.py (<RUN_FOLDER>\\scores\\<day>.npz).
Output (in OUT_FOLDER): full_frame_coverage.csv, hourly_debris.csv, window_coverage.png
"""

import os
import glob
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from PIL import Image

#%%### SETTINGS ###

PROJECT = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915"
FULL_FRAMES = os.path.join(PROJECT, "raw", "full_frames")
RUN_FOLDER = os.path.join(PROJECT, "Debris_filter_ft1")          # scores of all crops (apply_debris_filter.py)
OUT_FOLDER = os.path.join(PROJECT, "window_coverage")

FIRST_DAY, LAST_DAY = "20260818", "20260914"
FIELD_OF_VIEW_MM2 = 91 * 91                                       # camera area [mm], 4512 x 4512 px of 91/4512 mm (Monitor/config.py)
DEPTH_OF_FIELD_MM = 71                                            # depth of focus [mm]: the imaged volume is FIELD_OF_VIEW_MM2

BRIGHT_THRESHOLD = None            # pixel value (0-255) above which a full-frame pixel counts as covered;
                                   # None = automatic: the REFERENCE_PERCENTILE of the reference frames + MARGIN
REFERENCE_DAY = "20260818"         # a day with a clean window (only fine particles), to set the threshold
REFERENCE_PERCENTILE = 99.9
MARGIN = 10

### Flat (blind) areas.
FLAT_BLOCK_PX = 64                 # block size (64 px = 1.3 mm)
FLAT_LEVEL = 5                     # the preprocessing puts "nothing" at ~4
BLANK_FLAT_PERCENT = 99            # frames with at least this share of flat blocks are blank: left out of the coverage


FRAME_SKIP_CHANGE = pd.Timestamp("2026-08-30 11:43:25")           # logbook: frame_skip 2 -> 3 (2 s -> 3 s per frame)

os.makedirs(OUT_FOLDER, exist_ok=True)

#%%### FUNCTIONS ###

def parse_frame_names(paths):
    """frame name, frame counter, time and segmented area (mm2) from crop file names:
    frame_<YYYYMMDD>_<HHMMSS>_<counter>_crop_<NNN>_area_<mm2>.png"""
    parts = pd.Series(paths).str.extract(r"(frame_(\d{8})_(\d{6})_(\d+))_crop_\d+_area_([\d.]+)\.png$")
    return pd.DataFrame({"frame_name": parts[0].values,
                         "counter": parts[3].astype(np.int64).values,
                         "time": pd.to_datetime(parts[1] + parts[2], format="%Y%m%d%H%M%S").values,
                         "area_mm2": parts[4].astype(float).values})



def frame_time(name):
    """time from a full-frame name: frame_<YYYYMMDD>_<HHMMSS>_<counter>"""
    _, day, hms, _ = name.split("_")
    return pd.to_datetime(day + hms, format="%Y%m%d%H%M%S")

#%%### 1. FULL FRAMES: percentage of covered pixels ###

# load the full frames in the time range, sorted by name (day + time)
frame_files = sorted(f for f in glob.glob(os.path.join(FULL_FRAMES, "*", "*.png")) if FIRST_DAY <= os.path.basename(os.path.dirname(f)) <= LAST_DAY)
print(f"{len(frame_files)} full frames ({FIRST_DAY} - {LAST_DAY})")

### Caclulate threshold from the clean reference day
if BRIGHT_THRESHOLD is None:
    reference = [f for f in frame_files if os.path.basename(os.path.dirname(f)) == REFERENCE_DAY]
    reference_levels = [np.percentile(np.array(Image.open(f)), REFERENCE_PERCENTILE) for f in reference]
    BRIGHT_THRESHOLD = float(np.median(reference_levels) + MARGIN)
    print(f"BRIGHT_THRESHOLD = {BRIGHT_THRESHOLD:.0f} ({REFERENCE_PERCENTILE}th percentile of the {len(reference)} "
          f"frames of {REFERENCE_DAY}: median {np.median(reference_levels):.0f}, + {MARGIN})")

### Go through the full frames, calculate the covered and flat shares, and save to a CSV
rows = []
start_time = time.time()
for i, f in enumerate(frame_files):
    image = np.array(Image.open(f))
    name = os.path.basename(f)[:-4]

    ### Calculate the flat area: Share (%) of the FLAT_BLOCK_PX blocks in which no pixel is above FLAT_LEVEL: areas without any signal
    n = image.shape[0] // FLAT_BLOCK_PX # number of blocks along one side
    blocks = image[:n * FLAT_BLOCK_PX, :n * FLAT_BLOCK_PX].reshape(n, FLAT_BLOCK_PX, n, FLAT_BLOCK_PX) # reshape to blocks
    area_flat = 100 * (blocks.max(axis=(1, 3)) <= FLAT_LEVEL).mean()

    ### Calculate the covered area: share of pixels above BRIGHT_THRESHOLD
    area_covered = 100 * (image > BRIGHT_THRESHOLD).mean()

    rows.append(dict(frame_name=name, time=frame_time(name), covered_percent_of_frame=area_covered, flat_percent=area_flat, mean_brightness=float(image.mean())))
    if (i + 1) % 100 == 0:
        print(f"  {i + 1}/{len(frame_files)} frames ({(time.time() - start_time) / 60:.1f} min)")

# sort by time, mark blank frames, and save to CSV
full = pd.DataFrame(rows).sort_values("time")
full["blank"] = full["flat_percent"] >= BLANK_FLAT_PERCENT

### Coverage of the part of the window that can be seen (blank frames: unknown)
visible = 1 - full["flat_percent"] / 100
full["coverage_percent"] = np.where(full["blank"], np.nan, full["covered_percent_of_frame"] / visible.clip(lower=0.01))
full.to_csv(os.path.join(OUT_FOLDER, "full_frame_coverage.csv"), index=False)

### Pick N_EXAMPLES extreme frames, median frames and blank frames
N_EXAMPLES = 4
example_idx_extreme = (full["coverage_percent"].nsmallest(N_EXAMPLES).index, full["coverage_percent"].nlargest(N_EXAMPLES).index)
example_idx_median = full["coverage_percent"].sub(full["coverage_percent"].median()).abs().nsmallest(N_EXAMPLES).index
example_idx_empty = full["coverage_percent"].sub(0).abs().nsmallest(N_EXAMPLES).index
example_idx_blank = full.index[full["blank"]][:N_EXAMPLES]

#%% Plot example frames: N_EXAMPLES per category (rows), with the flat area (yellow) and the debris (purple) shaded

examples = {"lowest coverage": example_idx_extreme[0],
            "median coverage": example_idx_median,
            "highest coverage": example_idx_extreme[1],
            "closest to 0 %": example_idx_empty,
            "blank frame": example_idx_blank}
DISPLAY_STEP = 4                   # show every 4th pixel (4512 -> 1128 px): full-size RGBA overlays take ~300 MB each

fig, axes = plt.subplots(len(examples), N_EXAMPLES, figsize=(4 * N_EXAMPLES, 4.3 * len(examples)), squeeze=False)
for ax in axes.flat:
    ax.axis("off")                 # also hides the empty panels, e.g. when there are fewer than N_EXAMPLES blank frames
for r, (label, indices) in enumerate(examples.items()):
    for col, idx in enumerate(indices):
        row = full.loc[idx]
        frame_file = next(f for f in frame_files if os.path.basename(f)[:-4] == row["frame_name"])
        image = np.array(Image.open(frame_file))

        ### Same masks as in the loop above
        n = image.shape[0] // FLAT_BLOCK_PX
        blocks = image[:n * FLAT_BLOCK_PX, :n * FLAT_BLOCK_PX].reshape(n, FLAT_BLOCK_PX, n, FLAT_BLOCK_PX)
        flat_blocks = blocks.max(axis=(1, 3)) <= FLAT_LEVEL           # n x n blocks, True = flat
        debris = image > BRIGHT_THRESHOLD                              # every pixel, True = covered

        ### Downsample for display (a display pixel is debris if any of its pixels is, so thin debris stays visible)
        h, w = image.shape[0] // DISPLAY_STEP, image.shape[1] // DISPLAY_STEP
        image_small = image[:h * DISPLAY_STEP:DISPLAY_STEP, :w * DISPLAY_STEP:DISPLAY_STEP]
        debris_small = debris[:h * DISPLAY_STEP, :w * DISPLAY_STEP].reshape(h, DISPLAY_STEP, w, DISPLAY_STEP).any(axis=(1, 3))
        flat_px = np.repeat(np.repeat(flat_blocks, FLAT_BLOCK_PX // DISPLAY_STEP, axis=0), FLAT_BLOCK_PX // DISPLAY_STEP, axis=1)
        flat_small = np.zeros((h, w), dtype=bool)
        flat_small[:flat_px.shape[0], :flat_px.shape[1]] = flat_px    # the edge strip outside whole blocks stays unshaded

        ### Coloured overlay: yellow = flat, purple = debris
        overlay = np.zeros((h, w, 4), dtype=np.float32)
        overlay[flat_small] = (1.0, 0.85, 0.0, 0.45)
        overlay[debris_small] = (0.55, 0.0, 0.75, 0.8)

        axes[r, col].imshow(image_small, cmap="gray")
        axes[r, col].imshow(overlay)
        axes[r, col].set_title(f"{label}: {row['frame_name']}\ncoverage {row['coverage_percent']:.2f}%, "
                               f"flat {row['flat_percent']:.1f}%", fontsize=8)

fig.legend(handles=[Patch(color=(1.0, 0.85, 0.0), alpha=0.45, label=f"flat: no pixel > {FLAT_LEVEL} in a {FLAT_BLOCK_PX} px block"),
                    Patch(color=(0.55, 0.0, 0.75), alpha=0.8, label=f"debris: pixel > {BRIGHT_THRESHOLD:.0f}")],
           loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(os.path.join(OUT_FOLDER, "example_frames.png"), dpi=200)
plt.show()

#%% Plot flat and covered shares over time, with the blank frames marked
plt.figure(figsize=(12, 3))
plt.scatter(full["time"], full["flat_percent"], color="tab:purple", marker=".", s=16, label="flat (blind) part")
plt.scatter(full["time"], full["covered_percent_of_frame"], color="tab:orange", marker=".", s=16, label="covered (bright debris)")
plt.plot(full.loc[full["blank"], "time"], full.loc[full["blank"], "flat_percent"], "x", color="black", label="blank frame")
plt.ylabel("share of the frame, %")
plt.title("Full frames: flat (blind) and covered (bright debris) parts of the window")
plt.xlim(full["time"].min(), full["time"].max())
plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.legend()

#%%### 2. CROPS: debris area per frame ###

score_files = sorted(f for f in glob.glob(os.path.join(RUN_FOLDER, "scores", "*.npz"))
                     if FIRST_DAY <= os.path.basename(f)[:-4] <= LAST_DAY)
crops = []
for f in score_files:
    with np.load(f, allow_pickle=True) as scores:
        day = parse_frame_names([os.path.basename(str(p)) for p in scores["paths"]])
        day["p_organism"] = scores["p_organism"]
        threshold = float(scores["threshold"])
    crops.append(day)
crops = pd.concat(crops, ignore_index=True)
crops["is_debris"] = crops["p_organism"] <= threshold
crops["debris_area_mm2"] = np.where(crops["is_debris"], crops["area_mm2"], 0.0)
print(f"{len(crops)} crops in {crops['frame_name'].nunique()} frames; debris filter threshold {threshold}")

### Per frame (frames that have at least one crop)
per_frame = crops.groupby("frame_name").agg(
    time=("time", "first"), counter=("counter", "first"), n_crops=("area_mm2", "size"),
    n_debris=("is_debris", "sum"), debris_area_mm2=("debris_area_mm2", "sum"))
per_frame["debris_percent"] = 100 * per_frame["debris_area_mm2"] / FIELD_OF_VIEW_MM2
per_frame["saturated"] = per_frame["n_crops"] >= 5

### Per hour. Frames without crops leave no files, so count the frames from the frame counter: within one hour the
### counter goes up by one per processed frame (a restart of the pipeline resets it: then use the nominal number).
per_frame["hour"] = per_frame["time"].dt.floor("h")
hourly = per_frame.groupby("hour").agg(
    frames_with_crops=("n_crops", "size"), counter_first=("counter", "min"), counter_last=("counter", "max"),
    debris_area_mm2=("debris_area_mm2", "sum"), saturated_frames=("saturated", "sum"))
nominal = np.where(hourly.index < FRAME_SKIP_CHANGE, 3600 / 2, 3600 / 3)
span = hourly["counter_last"] - hourly["counter_first"] + 1
hourly["frames"] = np.where((span >= hourly["frames_with_crops"]) & (span <= 1.1 * nominal), span, nominal)
hourly["debris_percent_per_frame"] = 100 * hourly["debris_area_mm2"] / hourly["frames"] / FIELD_OF_VIEW_MM2
hourly["saturated_percent"] = 100 * hourly["saturated_frames"] / hourly["frames"]
hourly.to_csv(os.path.join(OUT_FOLDER, "hourly_debris.csv"))
print(f"{len(hourly)} hours with crops; mean debris coverage per frame (crops): "
      f"median {hourly['debris_percent_per_frame'].median():.3f}%, max {hourly['debris_percent_per_frame'].max():.2f}%")


### Plot the debris area per frame over time
plt.figure(figsize=(12, 4))
plt.plot(per_frame["time"], per_frame["debris_percent"], ".", color="tab:grey", alpha=0.2, markersize=2)
plt.plot(hourly.index, hourly["debris_percent_per_frame"], "-", color="tab:orange", linewidth=1, label="hourly mean")
plt.axhline(100 * FIELD_OF_VIEW_MM2 /FIELD_OF_VIEW_MM2, color="grey", linestyle=":", label="field of view")
plt.axhline(100 * 5 * 0.5 / FIELD_OF_VIEW_MM2, color="grey", linestyle=":", label="5 crops of 0.5 mm2")
plt.title(f"Debris area per frame (crops): {len(per_frame)} frames, median {per_frame['debris_percent'].median():.3f}%, max {per_frame['debris_percent'].max():.2f}%")
plt.ylabel("debris area, % of the field of view")
plt.xlabel("time")
plt.xlim(full["time"].min(), full["time"].max())
plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.legend()

#%% Calculate the total covered area per frame 

### Interpolate the full-frame coverage to the times of the crops, and compare the two measures on the same frames
per_frame = per_frame.merge(full[["frame_name", "coverage_percent"]], on="frame_name", how="left")
per_frame["coverage_percent_interp"] = np.interp(per_frame["time"].astype(np.int64), full["time"].astype(np.int64), full["coverage_percent"])
per_frame.to_csv(os.path.join(OUT_FOLDER, "per_frame_debris.csv"), index=False)
print(f"{len(per_frame)} frames with crops, of which {per_frame['coverage_percent'].notna().sum()} have a full-frame coverage value")

#%%### PLOT: both measures over time, and on the same frames ###

### Plot debris coverage over time (full frames and crops)
plt.figure(figsize=(12, 4))
plt.plot(full["time"], full["coverage_percent"], linewidth=1, label="full frames")
# plt.plot(hourly.index, hourly["debris_percent_per_frame"], "-", color="tab:orange", linewidth=1, label="hourly mean (crops)")
# plt.axhline(100 * FIELD_OF_VIEW_MM2 /FIELD_OF_VIEW_MM2, color="grey", linestyle=":", label="field of view")
# plt.axhline(100 * 5 * 0.5 / FIELD_OF_VIEW_MM2, color="grey", linestyle=":", label="5 crops of 0.5 mm2")
# plt.title(f"Debris coverage over time: {len(full)} full frames, {len(per_frame)} frames with crops; "
        #   f"full-frame median {full['coverage_percent'].median():.2f}%, max {full['coverage_percent'].max():.1f}%; "
        #   f"crops median {per_frame['debris_percent'].median():.3f}%, max {per_frame['debris_percent'].max():.2f}%")
plt.ylabel("debris coverage, % of the field of view")
plt.xlabel("time")
plt.xlim(full["time"].min(), full["time"].max())
plt.ylim(0, 100)
plt.grid(alpha=0.3)
# plt.legend()

# %%
