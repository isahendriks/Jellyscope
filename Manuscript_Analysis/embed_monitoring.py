#%%### PACKAGES ###
"""
Batch-embeds ALL monitoring crops (millions) and the training crops with DINOv2, and saves the embeddings
to disk so they can be analysed later (kNN, clustering, ...) without embedding again.

Same model and transform as embed_images.py, so the results are directly comparable.

Run it from a terminal, not cell by cell (the DataLoader workers need the `if __name__ == "__main__"` guard on Windows):
    <venv>\Scripts\python.exe Manuscript_Analysis\embed_monitoring.py

Output (in OUTPUT_PATH):
    monitoring\<day>.npz      one file per day folder
    training_<name>.npz       one file per training set
Every .npz contains:
    embeddings   [N, 768] float16, raw DINOv2 output (NOT L2-normalized and WITHOUT size column,
                 so normalization and w_size can still be changed in the analysis)
    paths        [N] full path of every crop
    width, height [N] crop size in pixels, size_mm2 [N] = width * height * PIXEL_SIZE_MM**2 (crop BOX area)
load_embeddings() also adds object_area_mm2 [N]: the segmented object area from the file names.
    labels       [N] class names (training files only)

Resumable: a day that already has its .npz is skipped, so the script can be stopped and started again.
"""
import os
import time
import subprocess

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
from PIL import Image

#%%### SETTINGS ###

### Monitoring crops: the local copy on C: (one subfolder per day)
CROPS_PATH = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\raw\crops"

### Training sets to embed as well (name -> folder with one subfolder per class)
TRAINING_SETS = {
    "histogram_segmentation": r"C:\Users\Admin\Documents\Jellyscope\Training data\class_classifier\histogram_segmentation",
    "histogram_segmentation_monitoring_style": r"C:\Users\Admin\Documents\Jellyscope\Training data\class_classifier\histogram_segmentation_monitoring_style",
}

### Where the embeddings are saved
OUTPUT_PATH = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\embeddings_dinov2_vitb14_reg"
MODEL_NAME = "dinov2_vitb14_reg"

### Fine-tuned model (made by finetune_dinov2.py) instead of the original DINOv2. None = original DINOv2 -> OUTPUT_PATH.
### With a fine-tuned model the embeddings go to FINETUNED_OUTPUT_PATH, so the original embeddings are never overwritten.
FINETUNED_MODEL =  r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis\finetuned_models\dinov2_multitask_ft2.pth"
FINETUNED_OUTPUT_PATH = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\embeddings_dinov2_vitb14_reg_ft2"
PIXEL_SIZE_MM = 0.02    # same pixel size as Train_ViT.py / embed_images.py
BATCH_SIZE = 256
NUM_WORKERS = 16        # processes that read + transform images while the GPU embeds
N_LIMIT_PER_DAY = None  # e.g. 500 to test on a few crops per day first, None = all
SKIP_IF_COPYING = True  # stop if robocopy is still running (a day folder could still be incomplete)
REQUIRE_GPU = True      # stop if there is no GPU (on the CPU millions of crops would take days)

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg')

#%%### TRANSFORM (same as embed_images.py) ###

class PadToSquare:
    def __call__(self, img):
        w, h = img.size
        if w == h:
            return img

        diff = abs(w - h)
        if w < h:
            left = diff // 2
            right = diff - left
            padding = (left, 0, right, 0)
        else:
            top = diff // 2
            bottom = diff - top
            padding = (0, top, 0, bottom)

        return TF.pad(img, padding, fill=0)

transform = T.Compose([
    PadToSquare(),
    T.Resize((224, 224)),          # side lengths must be multiples of 14
    T.ToTensor(),                  # PIL -> float tensor [0,1], shape [3,H,W]
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

#%%### DATASET ###

class CropDataset(Dataset):
    """Loads crops from a list of paths. Returns the transformed image and its original size.
    Unreadable images return None and are dropped by collate_skip_broken."""
    def __init__(self, paths, image_transform=None):
        self.paths = paths
        self.image_transform = transform if image_transform is None else image_transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            return None
        w, h = img.size
        return self.image_transform(img), i, w, h

def collate_skip_broken(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    images = torch.stack([b[0] for b in batch])
    indices = torch.tensor([b[1] for b in batch])
    widths = torch.tensor([b[2] for b in batch])
    heights = torch.tensor([b[3] for b in batch])
    return images, indices, widths, heights

#%%### FUNCTIONS ###

def list_images(folder):
    """All image files in a folder, sorted so the order is the same every run."""
    with os.scandir(folder) as entries:
        files = [entry.path for entry in entries
                 if entry.name.lower().endswith(IMAGE_EXTENSIONS) and not entry.name.startswith('._')]
    return sorted(files)

def embed_paths(model, device, paths, description, image_transform=None):
    """Embeds a list of image paths. Returns (embeddings, kept_paths, widths, heights); unreadable images are left out.
    image_transform: None = the original transform (for the original DINOv2)."""
    loader = DataLoader(CropDataset(paths, image_transform), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                        collate_fn=collate_skip_broken, pin_memory=True, persistent_workers=False)
    embeddings, indices, widths, heights = [], [], [], []
    start_time = time.time()
    n_done = 0
    for batch in loader:
        if batch is None:
            continue
        images, batch_indices, batch_widths, batch_heights = batch
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            batch_embeddings = model(images.to(device, non_blocking=True))
        embeddings.append(batch_embeddings.float().cpu().numpy().astype(np.float16))
        indices.append(batch_indices.numpy())
        widths.append(batch_widths.numpy())
        heights.append(batch_heights.numpy())
        n_done += len(images)
        elapsed = time.time() - start_time
        print(f"  {description}: {n_done}/{len(paths)} crops, {n_done / elapsed:.0f} crops/s", end="\r")
    print()

    if len(embeddings) == 0:
        return np.zeros((0, 768), np.float16), np.array([]), np.array([]), np.array([])
    indices = np.concatenate(indices)
    kept_paths = np.array(paths)[indices]
    n_broken = len(paths) - len(indices)
    if n_broken:
        print(f"  WARNING: {n_broken} unreadable images skipped")
    return np.concatenate(embeddings), kept_paths, np.concatenate(widths), np.concatenate(heights)

def save_npz(file, **arrays):
    """Saves to a temporary file first, then renames, so a half-written file never looks finished."""
    tmp_file = file[:-4] + "_tmp.npz"
    np.savez(tmp_file, **arrays)
    os.replace(tmp_file, file)

def load_embeddings(output_path=OUTPUT_PATH, days=None, training_set=None):
    """For the analysis: loads saved embeddings back into one dictionary of arrays.
    days=None loads all days, or e.g. days=['20260818', '20260819'].
    training_set='histogram_segmentation' loads that training file instead of the monitoring days.
    Usage:  from embed_monitoring import load_embeddings
            monitoring = load_embeddings(days=['20260818'])
            training = load_embeddings(training_set='histogram_segmentation_monitoring_style')"""
    if training_set is not None:
        files = [os.path.join(output_path, f"training_{training_set}.npz")]
    else:
        monitoring_path = os.path.join(output_path, "monitoring")
        available = sorted(f[:-4] for f in os.listdir(monitoring_path) if f.endswith(".npz") and not f.endswith("_tmp.npz"))
        files = [os.path.join(monitoring_path, f"{day}.npz") for day in (days if days is not None else available)]
    parts = [np.load(f) for f in files]
    data = {key: np.concatenate([p[key] for p in parts]) for key in parts[0].keys()}
    ### Segmented object area from the file names (NaN where the name has none, e.g. lab training crops)
    from Manuscript_Analysis.functions.dinov2_model import object_areas
    data["object_area_mm2"] = object_areas(data["paths"])
    print(f"Loaded {len(data['embeddings'])} embeddings from {len(files)} file(s)")
    return data

def robocopy_running():
    result = subprocess.run(["tasklist", "/FI", "IMAGENAME eq robocopy.exe"], capture_output=True, text=True)
    return "robocopy.exe" in result.stdout.lower()

#%%### MAIN ###

if __name__ == "__main__":

    ### Command-line options override the settings above, e.g. for the overnight run (run_embed_finetuned.ps1):
    ###   python embed_monitoring.py --finetuned-model <...\dinov2_multitask_ft1.pth> --output-path <...\embeddings_..._ft1>
    import argparse
    parser = argparse.ArgumentParser(description="Embed all monitoring crops (and the training sets) with DINOv2.")
    parser.add_argument("--finetuned-model", default=FINETUNED_MODEL, help="fine-tuned model (.pth from finetune_dinov2.py); default = original DINOv2")
    parser.add_argument("--output-path", default=None, help="output folder for the fine-tuned embeddings (default FINETUNED_OUTPUT_PATH)")
    parser.add_argument("--limit-per-day", type=int, default=N_LIMIT_PER_DAY, help="only the first N crops per day (for a quick test)")
    args = parser.parse_args()
    FINETUNED_MODEL = args.finetuned_model
    if args.output_path is not None:
        FINETUNED_OUTPUT_PATH = args.output_path
    N_LIMIT_PER_DAY = args.limit_per_day
    print(f"=== embed_monitoring.py started {time.strftime('%Y-%m-%d %H:%M:%S')} ===", flush=True)

    if SKIP_IF_COPYING and robocopy_running():
        raise SystemExit("robocopy is still running, so some day folders may be incomplete. "
                         "Wait until the copy is finished (or set SKIP_IF_COPYING = False).")

    ### GPU + model
    if REQUIRE_GPU and not torch.cuda.is_available():
        raise SystemExit("No GPU available -- stopping instead of embedding millions of crops on the CPU.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if FINETUNED_MODEL is None:
        model = torch.hub.load("facebookresearch/dinov2", MODEL_NAME)
        image_transform = transform
        out_path = OUTPUT_PATH
    else:
        ### Fine-tuned model: only its embedder (stem + DINOv2), with the transform that belongs to it
        from Manuscript_Analysis.functions.dinov2_model import load_model, make_transform
        finetuned, saved_model = load_model(FINETUNED_MODEL)
        model = finetuned.embedder
        image_transform = make_transform(saved_model["config"]["use_stem"])
        out_path = FINETUNED_OUTPUT_PATH
        if os.path.normcase(os.path.abspath(out_path)) == os.path.normcase(os.path.abspath(OUTPUT_PATH)):
            raise SystemExit("FINETUNED_OUTPUT_PATH is the folder of the original embeddings -- choose another folder.")
        print(f"Fine-tuned model: {FINETUNED_MODEL} (stem: {saved_model['config']['use_stem']}) -> {out_path}")
    model.eval().to(device)

    os.makedirs(os.path.join(out_path, "monitoring"), exist_ok=True)

    ### Which model made the embeddings in this folder. On a restart (resume), refuse to continue with a different
    ### model, otherwise the folder would end up with days embedded by two different models.
    model_id = MODEL_NAME if FINETUNED_MODEL is None else (
        f"{os.path.abspath(FINETUNED_MODEL)} | {os.path.getsize(FINETUNED_MODEL)} bytes | modified {time.ctime(os.path.getmtime(FINETUNED_MODEL))}")
    info_file = os.path.join(out_path, "model_info.txt")
    if os.path.exists(info_file):
        with open(info_file, encoding="utf-8") as f:
            previous_id = f.read().strip()
        if previous_id != model_id:
            raise SystemExit(f"{out_path} already has embeddings from another model:\n  {previous_id}\n"
                             f"now:\n  {model_id}\nUse another --output-path (or delete the folder).")
    elif any(f.endswith(".npz") for f in os.listdir(os.path.join(out_path, "monitoring"))):
        print(f"WARNING: {out_path} has embeddings but no model_info.txt -- assuming they are from this model.")
    with open(info_file, "w", encoding="utf-8") as f:
        f.write(model_id + "\n")

    ### Training sets (small, done first)
    for name, training_path in TRAINING_SETS.items():
        out_file = os.path.join(out_path, f"training_{name}.npz")
        if os.path.exists(out_file):
            print(f"Training set '{name}' already done, skipping.")
            continue
        if not os.path.isdir(training_path):
            print(f"WARNING: training set '{name}' not found at {training_path}, skipping.")
            continue
        class_names = sorted(c for c in os.listdir(training_path) if os.path.isdir(os.path.join(training_path, c)))
        paths, labels = [], []
        for class_name in class_names:
            class_files = list_images(os.path.join(training_path, class_name))
            paths.extend(class_files)
            labels.extend([class_name] * len(class_files))
        label_of_path = dict(zip(paths, labels))

        embeddings, kept_paths, widths, heights = embed_paths(model, device, paths, f"training {name}", image_transform)
        save_npz(out_file, embeddings=embeddings, paths=kept_paths, width=widths, height=heights,
                 size_mm2=widths * heights * PIXEL_SIZE_MM**2,
                 labels=np.array([label_of_path[p] for p in kept_paths]))
        print(f"Saved {len(kept_paths)} training embeddings to {out_file}")

    ### Monitoring crops, one day at a time
    days = sorted(d for d in os.listdir(CROPS_PATH) if os.path.isdir(os.path.join(CROPS_PATH, d)))
    print(f"Found {len(days)} day folders in {CROPS_PATH}")
    total_start = time.time()
    for i, day in enumerate(days):
        out_file = os.path.join(out_path, "monitoring", f"{day}.npz")
        if os.path.exists(out_file):
            print(f"[{i + 1}/{len(days)}] {day} already done, skipping.")
            continue

        paths = list_images(os.path.join(CROPS_PATH, day))
        if N_LIMIT_PER_DAY is not None:
            paths = paths[:N_LIMIT_PER_DAY]
        print(f"[{i + 1}/{len(days)}] {day}: {len(paths)} crops")

        embeddings, kept_paths, widths, heights = embed_paths(model, device, paths, day, image_transform)
        save_npz(out_file, embeddings=embeddings, paths=kept_paths, width=widths, height=heights,
                 size_mm2=widths * heights * PIXEL_SIZE_MM**2)
        print(f"  saved to {out_file}, total time {(time.time() - total_start) / 60:.1f} min")

    print("Done.")
