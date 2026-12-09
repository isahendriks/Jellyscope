#%%### PACKAGES ###
"""
Figure of the training data: one example crop per organism, with a scale bar, the scientific name and the number of
labelled crops. The species of one group are drawn together in a shaded box headed by the group (with the group total
and how many crops are identified only to the group); the other organisms fill the remaining places.

    figure          WIDTH_MM wide, all text FONT_SIZE pt; PNG (600 dpi) + PDF + SVG in OUT_FOLDER
    what is shown   BOXES (group -> its species) and SINGLES (organisms without species), in that order
    counts          labelled crops from merged_labels.csv (merge_labels.py)
    display         contrast stretched per crop (percentiles), zoomed to the organism (ZOOM_TO_OBJECT)

CHOOSING THE IMAGES: per organism, the TOP_CERTAIN crops with the highest classification certainty AND the whole
organism inside the crop (its largest bright region doesn't touch the crop edge), sorted by sharpness (variance of the
Laplacian over the organism, at a common scale). The figure uses the sharpest (#0) unless you choose another:
<FIGURE_NAME>_candidates.png shows them numbered #0, #1, ... (the one used in red); put a number in CHOICE
(e.g. {"Labriidae": 3}) or any crop file in CHOICE_FILE, and run the FIGURE cell again.
Certainty (MODEL_FILE, train_heads.py): organisms with a class of their own: p(group) x p(species | group), only crops
it classifies right; species without a class (beroe, ...): p(their group); organisms the model has no class for
(hydrozoa, ...): p_organism.
Needs torch (the Pipeline_development .venv).
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy import ndimage
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope")
sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis")
from Manuscript_Analysis.functions.dinov2_model import load_model, within_group_log_softmax
from embed_monitoring import load_embeddings

#%%### SETTINGS ###

MODEL_FILE = r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis\finetuned_models\dinov2_multitask_ft2h1.pth"
EMBEDDINGS_PATH = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\embeddings_dinov2_vitb14_reg_ft2"
LABEL_FILE = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\Debris_filter_ft2\merged_labels.csv"
OUT_FOLDER = r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis\finetuned_models"
FIGURE_NAME = "training_data"

WIDTH_MM = 180
FONT_SIZE = 8
N_COLUMNS = 6                      # crops per row
PIXEL_SIZE_MM = 91 / 4512          # field of view 91 mm over 4512 px (as track_duplicates.py); crops are at full resolution

### What is shown (merged_labels.csv names): boxes = a group with its species; singles = organisms without species
BOXES = {
    "Copepoda":   ["calanus", "centropages"],
    "Fish":       ["Labriidae", "gobiidae"],
    "Ctenophora": ["mnemiopsis", "mnemiopsis larvae", "pleurobrachia", "beroe"],
}
SINGLES = ["Oikopleura", "tbd - hydrozoa", "chaetognath", "Penilia", "amphipod", "barnacle exuviae", "Luidia", "lancelet"]

### Names as printed: (text, italic) pieces; ("\n", False) starts a new line. Check these!
NAMES = {
    "Copepoda":         [("Copepoda", False)],
    "Fish":             [("Fish", False)],
    "Ctenophora":       [("Ctenophora", False)],
    "calanus":          [("Calanus", True), (" sp.", False)],
    "centropages":      [("Centropages", True), (" sp.", False)],
    "Labriidae":        [("Labridae", False)],
    "gobiidae":         [("Gobiidae", False)],
    "mnemiopsis":       [("Mnemiopsis leidyi", True)],
    "mnemiopsis larvae": [("M. leidyi", True), (" (larva)", False)],
    "pleurobrachia":    [("Pleurobrachia", True), (" sp.", False)],
    "beroe":            [("Beroe", True), (" sp.", False)],
    "Oikopleura":       [("Oikopleura", True), (" sp.", False)],
    "tbd - hydrozoa":   [("Hydrozoa", False)],
    "chaetognath":      [("Chaetognatha", False)],
    "Penilia":          [("Penilia avirostris", True)],
    "amphipod":         [("Amphipoda", False)],
    "shrimp":           [("Caridea", False)],
    "crab":             [("Brachyura", False)],
    "barnacle exuviae": [("Cirripedia", False), ("\n", False), ("(exuviae)", False)],
    "Luidia":           [("Luidia", True), (" sp.", False)],
    "lancelet":         [("Lancelet", True), (" sp.", False)],
}

### Choosing the images (see the top): of the TOP_CERTAIN most certain crops with the whole organism inside the crop,
### the candidates are sorted by sharpness: #0 (the default) = the sharpest. Override with a number or a crop file.
TOP_CERTAIN = 10
CHOICE = {
    "Labriidae": 6,  
    "gobiidae": 5,  
    "mnemiopsis": 3,  
    "mnemiopsis larvae": 1,
    "pleurobrachia": 7,    # #0 in the Gobiidae row
    "centropages": 2,      # #3 in the Labriidae row
    "calanus": 3,
    "beroe": 1,
    "Oikopleura": 2,  
    "tbd - hydrozoa": 6, 
    "chaetognath": 0,
    "Penilia": 0,
    "amphipod": 7,
    "barnacle exuviae": 0,
    "Luidia": 0,
    "lancelet": 8,     
                 }                 # e.g. {"Labriidae": 1}
CHOICE_FILE = {                    # e.g. {"crab": r"C:\...\frame_..._crop_000_area_12.3.png"}
    "shrimp": r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\raw\crops\20260824\frame_20260824_004223_00012437_crop_003_area_423.11.png",   # facing the camera
}
MAX_CHECKED = 100                  # crops checked per organism (by certainty) to find TOP_CERTAIN whole ones
SHARPNESS_SIZE = 256               # the organism's view is scaled to this many pixels before measuring sharpness
ZOOM_TO_OBJECT = True
ZOOM_MARGIN = 0.25                 # margin around the organism, share of its size
CONTRAST_PERCENTILES = (1, 99.8)
OBJECT_LEVEL = 0.25                # brightness (after stretching) that counts as organism

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
plt.rcParams.update({"font.size": FONT_SIZE, "font.family": "sans-serif", "mathtext.fontset": "custom",
                     "mathtext.rm": "DejaVu Sans", "mathtext.it": "DejaVu Sans:italic", "pdf.fonttype": 42, "svg.fonttype": "none"})

def name_of(key):
    """Mathtext string: italic pieces in italics, '\\n' pieces as line breaks."""
    pieces = NAMES.get(key, [(key, False)])
    return "".join("\n" if t == "\n" else (r"$\mathit{" + t.replace(" ", r"\ ") + "}$" if italic else t) for t, italic in pieces)

#%%### LABELS, COUNTS ###

labels = pd.read_csv(LABEL_FILE)
labels = labels[labels["level"].isin(["species", "group", "tbd"]) & labels["label"].notna()].reset_index(drop=True)
shown = [s for sp in BOXES.values() for s in sp] + SINGLES

def crops_of(key):
    """Labelled crops of one shown organism: its label (species / tbd - X), or its group (singles)."""
    box_species = [s for sp in BOXES.values() for s in sp]
    if key in box_species or key not in labels["group"].values:          # a species, or a 'tbd - X' label
        return (labels["label"] == key).to_numpy()
    return ((labels["group"] == key) & labels["level"].isin(["species", "group"])).to_numpy()

count = {key: int(crops_of(key).sum()) for key in shown}
group_n = {g: int(((labels["group"] == g) & labels["level"].isin(["species", "group"])).sum()) for g in BOXES}
group_level_n = {g: int(((labels["group"] == g) & (labels["level"] == "group")).sum()) for g in BOXES}
print(pd.DataFrame({"n": count}).to_string())
print("Groups:", {g: (group_n[g], f"{group_level_n[g]} to group only") for g in BOXES})

#%%### RANKING THE CROPS ###

model, saved = load_model(MODEL_FILE, device)
group_classes, species_classes = list(saved["group_classes"]), list(saved["species_classes"])
species_group = np.asarray(saved["species_group"])
size_input = saved.get("settings", {}).get("SIZE_INPUT", "box")

def day_of(path):
    m = re.search(r"frame_(\d{8})_", os.path.basename(path))
    return m.group(1) if m else None

paths = labels["original_filepath"].to_numpy()
position = {p: i for i, p in enumerate(paths)}
emb = np.full((len(paths), model.embedder.embed_dim), np.nan, dtype=np.float32)
size = np.full(len(paths), 1e-4, dtype=np.float32)
for day in sorted({day_of(p) for p in paths} - {None}):
    try:
        data = load_embeddings(output_path=EMBEDDINGS_PATH, days=[day])
    except Exception:
        continue
    rows = [j for j, p in enumerate(data["paths"]) if str(p) in position]
    where = [position[str(data["paths"][j])] for j in rows]
    emb[where] = data["embeddings"][rows].astype(np.float32)
    size[where] = np.nan_to_num((data["object_area_mm2"] if size_input == "object_area" else data["size_mm2"])[rows], nan=1e-4)
found = ~np.isnan(emb[:, 0])
with torch.no_grad():
    out = model.forward_all(torch.tensor(np.nan_to_num(emb), device=device), torch.tensor(size, device=device))
    p_groups = torch.softmax(out["group"].float(), dim=1).cpu().numpy()
    p_organism = torch.sigmoid(out["organism"].float()).cpu().numpy()
    species_logits = out["species"].float()
group_of_label = dict(zip(labels["label"], labels["group"]))

def ranking(key):
    """Score of every crop of one organism (NaN = not a candidate)."""
    mask = crops_of(key) & found
    score = np.full(len(labels), np.nan)
    group_name = key if key in group_classes else group_of_label.get(key)
    if key in species_classes:                                   # species with a class: group and species right
        gi, si = group_classes.index(group_name), species_classes.index(key)
        allowed = torch.as_tensor(np.repeat((species_group == gi)[None, :], len(labels), 0), device=device)
        p_sp = within_group_log_softmax(species_logits, allowed).exp().cpu().numpy()
        right = (p_groups.argmax(1) == gi) & (p_sp.argmax(1) == si)
        score[mask & right] = (p_groups[:, gi] * p_sp[:, si])[mask & right]
    elif isinstance(group_name, str) and group_name in group_classes:   # group class (or a species without a class)
        gi = group_classes.index(group_name)
        right = p_groups.argmax(1) == gi
        score[mask & right] = p_groups[mask & right, gi]
    else:                                                        # no class in the model: the most organism-like
        score[mask] = p_organism[mask]
    if np.all(np.isnan(score)):                                  # nothing right: all its crops, by p_organism
        score[mask] = p_organism[mask]
    return score

#%%### IMAGES ###

def stretched(path):
    img = plt.imread(path).astype(np.float32)
    if img.ndim == 3:
        img = img[..., :3].mean(2)
    lo, hi = np.percentile(img, CONTRAST_PERCENTILES)
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)

def organism_mask(img):
    """The organism: the largest bright region (lightly smoothed, so its parts stay together)."""
    mask = ndimage.gaussian_filter(img, 2) > OBJECT_LEVEL
    regions, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, regions, range(1, n + 1))
    return regions == (np.argmax(sizes) + 1)

def touches_edge(path):
    """True if the organism reaches the border of the crop, i.e. it is (partly) outside the field."""
    mask = organism_mask(stretched(path))
    return bool(mask[:2].any() or mask[-2:].any() or mask[:, :2].any() or mask[:, -2:].any())

def sharpness(path):
    """Variance of the Laplacian over the organism, in its view scaled to SHARPNESS_SIZE pixels (so large and small
    crops are compared at the same scale). Higher = sharper."""
    img, (x0, x1, y0, y1) = load_view(path)
    view = img[int(max(y0, 0)):int(y1), int(max(x0, 0)):int(x1)]
    view = ndimage.zoom(view, SHARPNESS_SIZE / max(view.shape))
    mask = ndimage.binary_dilation(organism_mask(view), iterations=3)
    lap = ndimage.laplace(ndimage.gaussian_filter(view, 0.7))
    return float(lap[mask].var()) if mask.sum() > 20 else 0.0

def load_view(path):
    """The crop, contrast stretched, and the square part of it to show (pixels)."""
    img = stretched(path)
    h, w = img.shape
    x0, x1, y0, y1 = 0, w, 0, h
    if ZOOM_TO_OBJECT:
        mask = organism_mask(img)
        if mask.sum() > 20:
            ys, xs = np.where(mask)
            ya, yb, xa, xb = np.percentile(ys, 0.5), np.percentile(ys, 99.5), np.percentile(xs, 0.5), np.percentile(xs, 99.5)
            side = min(max(max(yb - ya, xb - xa) * (1 + 2 * ZOOM_MARGIN), 40), min(h, w))
            cx, cy = np.clip((xa + xb) / 2, side / 2, w - side / 2), np.clip((ya + yb) / 2, side / 2, h - side / 2)
            x0, x1, y0, y1 = cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2
    return img, (x0, x1, y0, y1)

def nice_bar(side_mm):
    """Scale bar length: a round number of about a fifth of the view or more."""
    for v in [0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20]:
        if v >= side_mm / 5:
            return v
    return 20

def draw_crop(ax, path, bar_font=FONT_SIZE):
    img, (x0, x1, y0, y1) = load_view(path)
    px = PIXEL_SIZE_MM
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, extent=(0, img.shape[1] * px, img.shape[0] * px, 0), interpolation="lanczos")
    ax.set_xlim(x0 * px, x1 * px)
    ax.set_ylim(y1 * px, y0 * px)
    side = (x1 - x0) * px
    bar = nice_bar(side)
    bx, by = x0 * px + 0.06 * side, y1 * px - 0.07 * side
    ax.add_patch(Rectangle((bx, by), bar, 0.03 * side, color="white", linewidth=0))
    label = f"{bar * 1000:.0f} µm" if bar < 1 else f"{bar:g} mm"
    ax.text(bx, by - 0.03 * side, label, color="white", ha="left", va="bottom", fontsize=bar_font,
            path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

#%%### CANDIDATES ###

### Per organism: the TOP_CERTAIN most certain crops whose organism lies entirely inside the crop, sharpest first
candidates = {}
for key in shown:
    score = ranking(key)
    order = [i for i in np.argsort(-np.nan_to_num(score, nan=-np.inf)) if not np.isnan(score[i])][:MAX_CHECKED]
    whole = [i for i in order if not touches_edge(paths[i])][:TOP_CERTAIN]
    if len(whole) < TOP_CERTAIN:
        print(f"  {key}: only {len(whole)} of the {len(order)} checked crops have the whole organism inside"
              + (" -> cut-off crops added" if len(whole) < min(TOP_CERTAIN, len(order)) else ""))
    cut = [i for i in order if i not in whole][:TOP_CERTAIN - len(whole)]
    ### Whole organisms sorted by sharpness; cut-off crops only after them (when there are too few whole ones)
    candidates[key] = [c for group_ in (whole, cut) for c in
                       sorted([(paths[i], float(score[i]), sharpness(paths[i])) for i in group_], key=lambda c: -c[2])]

fig, axes = plt.subplots(len(shown), TOP_CERTAIN, figsize=(1.9 * TOP_CERTAIN, 2.2 * len(shown)), squeeze=False)
for r, key in enumerate(shown):
    for c in range(TOP_CERTAIN):
        ax = axes[r, c]
        ax.axis("off")
        if c < len(candidates[key]):
            path, p, sharp = candidates[key][c]
            draw_crop(ax, path, bar_font=7)
            chosen = (CHOICE_FILE.get(key) == path) if key in CHOICE_FILE else c == CHOICE.get(key, 0)
            ax.set_title(f"{key} #{c}\np {p:.2f}, sharp {sharp * 1e3:.1f}", fontsize=8,
                         fontweight="bold" if chosen else "normal", color="tab:red" if chosen else "black")
fig.tight_layout()
fig.savefig(os.path.join(OUT_FOLDER, f"{FIGURE_NAME}_candidates.png"), dpi=110)
plt.close(fig)
print(f"Candidates: {os.path.join(OUT_FOLDER, FIGURE_NAME)}_candidates.png -> set CHOICE / CHOICE_FILE, run the FIGURE cell")

#%%### FIGURE ###

def example(key):
    if key in CHOICE_FILE:
        return CHOICE_FILE[key]
    return candidates[key][min(CHOICE.get(key, 0), len(candidates[key]) - 1)][0]

### Layout in mm. Boxes are packed into rows first; the singles fill the free places, then new rows
margin, gap, pad = 1.0, 2.5, 1.2
col_w = (WIDTH_MM - 2 * margin - (N_COLUMNS - 1) * gap) / N_COLUMNS
img_size = col_w - 2 * pad
line_mm = FONT_SIZE * 0.3528 * 1.2
header_h = line_mm + 1.5                          # group name + n above a box
n_lines = max(name_of(k).count("\n") + 1 for k in shown) + 1      # name lines + 'n = ...'
caption_h = n_lines * line_mm + 1.0

rows = []                                          # per row: list of (box group or None, keys, first column)
used = []
for g, sp in BOXES.items():
    if not rows or used[-1] + len(sp) > N_COLUMNS:
        rows.append([]); used.append(0)
    rows[-1].append((g, sp, used[-1])); used[-1] += len(sp)
singles = list(SINGLES)
for r in range(len(rows)):
    while singles and used[r] < N_COLUMNS:
        rows[r].append((None, [singles.pop(0)], used[r])); used[r] += 1
while singles:
    n_here = min(N_COLUMNS, len(singles))
    rows.append([(None, [singles.pop(0)], c) for c in range(n_here)])
row_heights = [(header_h if any(g for g, _, _ in row) else 0) + img_size + caption_h + 2 * pad for row in rows]
height_mm = sum(row_heights) + gap * (len(rows) - 1) + 2 * margin

fig = plt.figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4))
def axes_mm(x, y_top, w, h):
    return fig.add_axes([x / WIDTH_MM, 1 - (y_top + h) / height_mm, w / WIDTH_MM, h / height_mm])
overlay = fig.add_axes([0, 0, 1, 1], zorder=-1)
overlay.set_xlim(0, WIDTH_MM); overlay.set_ylim(height_mm, 0); overlay.axis("off")

y = margin
for row, row_h in zip(rows, row_heights):
    top = y + (header_h if any(g for g, _, _ in row) else 0)
    for g, keys, col in row:
        x = margin + col * (col_w + gap)
        if g:
            w = len(keys) * col_w + (len(keys) - 1) * gap
            overlay.add_patch(FancyBboxPatch((x, y), w, row_h, boxstyle="round,pad=0,rounding_size=2",
                                             facecolor="#ececec", edgecolor="#9a9a9a", linewidth=0.8))
            overlay.text(x + pad + 0.5, y + 1.2, f"{name_of(g)}  n = {group_n[g]}", ha="left", va="top",
                         fontsize=FONT_SIZE, fontweight="bold")
        for k, key in enumerate(keys):
            cx = x + k * (col_w + gap)
            draw_crop(axes_mm(cx + pad, top + pad, img_size, img_size), example(key))
            overlay.text(cx + col_w / 2, top + pad + img_size + 0.8, f"{name_of(key)}\nn = {count[key]}",
                         ha="center", va="top", fontsize=FONT_SIZE, linespacing=1.1)
    y += row_h + gap

for ext, dpi in [("png", 600), ("pdf", None), ("svg", None)]:
    fig.savefig(os.path.join(OUT_FOLDER, f"{FIGURE_NAME}.{ext}"), dpi=dpi)
print(f"Saved {os.path.join(OUT_FOLDER, FIGURE_NAME)}.png/.pdf/.svg  ({WIDTH_MM} x {height_mm:.0f} mm)")
plt.show()

# %%
