#%%### PACKAGES ###
"""
Builds a FiftyOne dataset to label monitoring crops as organism / debris / artefact, using the
DINOv2 embeddings saved by embed_monitoring.py.

The dataset contains (field 'source'):
    random          a random sample of monitoring crops, spread over all days (what the data really looks like)
    near_organism   monitoring crops closest to the organism training classes (organisms are ~1% of the data,
                    so a random sample alone has too few of them)
    training        the labeled training crops, so you can see in the embedding plot where the classes are

Fields per sample:
    source, day, size_mm2, width, height
    ground_truth     class of the training crops (training only), ground_truth_group = taxonomic group
    knn_prediction   nearest training class (5-NN vote) with its confidence, for every crop

Brain runs (computed from the saved embeddings, nothing is re-embedded):
    'dinov2_pca50_umap2d'   2D UMAP of the PCA-50 embeddings, for the Embeddings panel -> lasso-select and tag crops
    'dinov2_pca50_tsne2d'   2D t-SNE of the PCA-50 embeddings, same use
    'dinov2_pca50_umap3d', 'dinov2_pca50_tsne3d'   3D versions (shown in the App only with FiftyOne Enterprise)
    'dinov2_sim'            similarity index on the full embeddings -> "sort by similarity" to find more crops like one

Labelling in the app: select crops and give them a sample TAG: organism / debris / artefact / unsure.

Run once from a terminal:
    <venv>\\Scripts\\python.exe Manuscript_Analysis\\build_fiftyone_dataset.py
The app itself is served by serve_fiftyone_app.py (as a scheduled task, so it keeps running after SSH closes).
Open it from your own computer via an SSH tunnel:
    ssh -L 5151:localhost:5151 <user>@<server>    and browse to http://localhost:5151
"""
import os
import sys
import time

import numpy as np
import torch
import fiftyone as fo
import fiftyone.brain as fob
from sklearn.decomposition import PCA

sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis")
from embed_monitoring import load_embeddings, OUTPUT_PATH

#%%### SETTINGS ###

DATASET_NAME = "jellyscope_debris_filter_v1"
OVERWRITE = False                 # True = rebuild the dataset if it exists (tags on monitoring crops are kept, matched by file path)
TRAINING_SET = "histogram_segmentation"   # original training crops (not the brightness-corrected '_monitoring_style' ones)

### Latent space plots for the Embeddings panel: PCA to PCA_DIMS first, then t-SNE and UMAP to NUM_DIMS
PCA_DIMS = 50
NUM_DIMS = [2, 3]                 # 2D works in the free App; 3D needs FiftyOne Enterprise to be shown in the App

N_RANDOM = 50000                  # random monitoring crops, spread over the days proportionally
N_NEAR_ORGANISM = 10000           # monitoring crops closest to the organism training classes
INCLUDE_TRAINING = True           # add the labeled training crops to the dataset
K_NEIGHBOURS = 5

LAUNCH_APP = False                # True = start the app at the end (stops when the terminal/SSH closes;
                                  # use serve_fiftyone_app.py as a scheduled task to keep it running)
APP_PORT = 5151

### Training classes that count as debris (the rest counts as organism) when selecting 'near_organism' crops
DEBRIS_CLASSES = ['filament', 'filament_glo', 'detritus', 'detritus_glo', 'macro_filament', 'hairy_stuff']

taxonomic_groups = {
    'Ctenophora': ['mnemiopsis', 'pleurobrachia', 'beroe', 'small_ctenophore'],
    'Hydrozoa':   ['clytia_spp1', 'clytia_sp2', 'c_hemisphaerica', 'eutima_sp', 'obelia_sp', 's_tubulosa', 'narcomedusa', 'narcomedusa_group'],
    'Scyphozoa':  ['ephyra_larvae', 'cyanea_larvae'],
    'Other':      ['worm_like', 'chaetognath', 'shrimp', 'oikopleura', 'penilia', 'polychaete', 'lophophore_larvae', 'barnacle_exoskeleton'],
    'Copepods':   ['calanus', 'centropages', 'copepod'],
    'Aggregates': DEBRIS_CLASSES,
}
class_to_group = {c: g for g, members in taxonomic_groups.items() for c in members}

rng = np.random.default_rng(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#%%### FUNCTIONS ###

def l2_normalize(x):
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def knn_to_training(X, X_train_gpu, labels_train, k=K_NEIGHBOURS, batch=65536, exclude_self=False):
    """For every row of X (L2-normalized): k-NN vote over the training images (cosine similarity, on the GPU).
    exclude_self=True when X are the training images themselves (an image is not its own neighbour).
    Returns predicted class, vote fraction, and the highest similarity to any organism training image."""
    is_organism = torch.tensor([label not in DEBRIS_CLASSES for label in labels_train], device=device)
    class_names = np.array(sorted(set(labels_train)))
    label_index = torch.tensor(np.searchsorted(class_names, labels_train), device=device)
    predicted, confidence, organism_similarity = [], [], []
    for start in range(0, len(X), batch):
        x = torch.from_numpy(X[start:start + batch]).to(device)
        similarity = x @ X_train_gpu.T                                         # [batch, n_train]
        if exclude_self:
            rows_in_batch = torch.arange(len(x), device=device)
            similarity[rows_in_batch, start + rows_in_batch] = -1.0
        top_similarity, top_index = similarity.topk(k, dim=1)
        votes = torch.zeros(len(x), len(class_names), device=device)
        votes.scatter_add_(1, label_index[top_index], torch.ones_like(top_similarity))
        best_votes, best_class = votes.max(dim=1)
        predicted.append(best_class.cpu().numpy())
        confidence.append((best_votes / k).cpu().numpy())
        organism_similarity.append(similarity[:, is_organism].max(dim=1).values.cpu().numpy())
    return (class_names[np.concatenate(predicted)], np.concatenate(confidence), np.concatenate(organism_similarity))

#%%### MAIN ###

if __name__ == "__main__":

    saved_tags = {}
    if DATASET_NAME in fo.list_datasets():
        if not OVERWRITE:
            print(f"Dataset '{DATASET_NAME}' already exists, opening it (set OVERWRITE = True to rebuild).")
            dataset = fo.load_dataset(DATASET_NAME)
            if LAUNCH_APP:
                session = fo.launch_app(dataset, port=APP_PORT, remote=True)
                session.wait(-1)
            raise SystemExit
        ### Keep the tags: save them per file path, put them back on the same crops after rebuilding
        old_dataset = fo.load_dataset(DATASET_NAME)
        saved_tags = {fp: tags for fp, tags in zip(old_dataset.values("filepath"), old_dataset.values("tags")) if tags}
        np.save(os.path.join(OUTPUT_PATH, f"fiftyone_{DATASET_NAME}_tags_backup.npy"), saved_tags, allow_pickle=True)
        print(f"Saved the tags of {len(saved_tags)} crops (backup in the embeddings folder), rebuilding the dataset")
        fo.delete_dataset(DATASET_NAME)

    ### Training embeddings (reference for the kNN and the 'near_organism' selection)
    training = load_embeddings(training_set=TRAINING_SET)
    X_train = l2_normalize(training['embeddings'])
    labels_train = training['labels']
    X_train_gpu = torch.from_numpy(X_train).to(device)

    ### Go through all days: kNN for every crop, keep the random sample and the best organism candidates
    days = sorted(f[:-4] for f in os.listdir(os.path.join(OUTPUT_PATH, "monitoring")) if f.endswith(".npz") and not f.endswith("_tmp.npz"))
    n_per_day = {day: len(np.load(os.path.join(OUTPUT_PATH, "monitoring", f"{day}.npz"))['paths']) for day in days}
    n_total = sum(n_per_day.values())
    print(f"{n_total} monitoring crops in {len(days)} days")

    random_rows, candidate_rows = [], []
    start_time = time.time()
    for day in days:
        data = load_embeddings(days=[day])
        X = l2_normalize(data['embeddings'])
        predicted, confidence, organism_similarity = knn_to_training(X, X_train_gpu, labels_train)

        def rows(indices, source):
            return [dict(filepath=str(data['paths'][i]), day=day, source=source, embedding=X[i],
                         size_mm2=float(data['size_mm2'][i]), width=int(data['width'][i]), height=int(data['height'][i]),
                         knn_label=str(predicted[i]), knn_confidence=float(confidence[i]),
                         organism_similarity=float(organism_similarity[i])) for i in indices]

        ### Random sample, proportional to the size of the day
        n_random = int(round(N_RANDOM * n_per_day[day] / n_total))
        random_index = rng.choice(len(X), size=min(n_random, len(X)), replace=False)
        random_rows.extend(rows(random_index, "random"))

        ### Organism candidates: kNN votes for an organism class; keep the closest ones of this day
        organism_index = np.where(~np.isin(predicted, DEBRIS_CLASSES))[0]
        organism_index = np.setdiff1d(organism_index, random_index)
        organism_index = organism_index[np.argsort(-organism_similarity[organism_index])][:N_NEAR_ORGANISM]
        candidate_rows.extend(rows(organism_index, "near_organism"))
        print(f"  {day}: {len(X)} crops, {len(random_index)} random, {len(organism_index)} organism candidates "
              f"({(time.time() - start_time) / 60:.1f} min)")

    ### Over all days: keep the N_NEAR_ORGANISM candidates closest to an organism training image
    candidate_rows = sorted(candidate_rows, key=lambda r: -r['organism_similarity'])[:N_NEAR_ORGANISM]
    monitoring_rows = random_rows + candidate_rows
    print(f"Selected {len(random_rows)} random + {len(candidate_rows)} near-organism monitoring crops")

    ### Training crops with their labels
    training_rows = []
    if INCLUDE_TRAINING:
        predicted, confidence, organism_similarity = knn_to_training(X_train, X_train_gpu, labels_train, exclude_self=True)
        for i in range(len(X_train)):
            training_rows.append(dict(filepath=str(training['paths'][i]), day=None, source="training", embedding=X_train[i],
                                      size_mm2=float(training['size_mm2'][i]), width=int(training['width'][i]), height=int(training['height'][i]),
                                      knn_label=str(predicted[i]), knn_confidence=float(confidence[i]),
                                      organism_similarity=float(organism_similarity[i]), ground_truth=str(labels_train[i])))
    all_rows = monitoring_rows + training_rows

    ### Build the FiftyOne dataset
    dataset = fo.Dataset(DATASET_NAME)
    dataset.persistent = True
    samples = []
    for r in all_rows:
        sample = fo.Sample(filepath=r['filepath'], source=r['source'], day=r['day'], size_mm2=r['size_mm2'],
                           width=r['width'], height=r['height'], organism_similarity=r['organism_similarity'],
                           knn_prediction=fo.Classification(label=r['knn_label'], confidence=r['knn_confidence']))
        if 'ground_truth' in r:
            sample['ground_truth'] = fo.Classification(label=r['ground_truth'])
            sample['ground_truth_group'] = fo.Classification(label=class_to_group.get(r['ground_truth'], 'Unassigned'))
        if r['filepath'] in saved_tags:
            sample.tags = list(saved_tags[r['filepath']])
        samples.append(sample)
    dataset.add_samples(samples)
    print(f"Created dataset '{DATASET_NAME}' with {len(dataset)} samples")

    ### Embeddings in the same order as the samples were added
    embeddings = np.stack([r['embedding'] for r in all_rows])
    ids = dataset.values("id")
    assert len(ids) == len(embeddings)

    ### Also save them next to the other embeddings, for training the debris classifier later
    np.savez(os.path.join(OUTPUT_PATH, f"fiftyone_{DATASET_NAME}.npz"), ids=np.array(ids),
             filepaths=np.array([r['filepath'] for r in all_rows]), embeddings=embeddings.astype(np.float16))

    if saved_tags:
        print(f"Restored tags on {len(dataset.match_tags(dataset.distinct('tags')))} crops")

    ### Latent space plots for the Embeddings panel: PCA to 50 dims, then 3D UMAP and 3D t-SNE
    embeddings_pca = PCA(n_components=PCA_DIMS, random_state=42).fit_transform(embeddings)
    for num_dims in NUM_DIMS:
        print(f"Computing {num_dims}D UMAP visualization (a few minutes)...")
        fob.compute_visualization(dataset, embeddings=embeddings_pca, brain_key=f"dinov2_pca{PCA_DIMS}_umap{num_dims}d",
                                  method="umap", num_dims=num_dims, seed=42)
        print(f"Computing {num_dims}D t-SNE visualization (slower than UMAP, ~5-15 min for ~70k crops)...")
        fob.compute_visualization(dataset, embeddings=embeddings_pca, brain_key=f"dinov2_pca{PCA_DIMS}_tsne{num_dims}d",
                                  method="tsne", num_dims=num_dims, pca_dims=None, seed=42)

    ### Indexes, so the sidebar counts all values of these fields (otherwise: 'Incomplete search').
    ### Only text fields: indexes on the number fields (size_mm2, organism_similarity, confidence) seemed to
    ### make the App's sidebar charts crash ("Cannot read properties of undefined (reading 'stack')").
    for field in ["source", "day", "knn_prediction.label", "ground_truth.label", "ground_truth_group.label"]:
        dataset.create_index(field)

    ### Similarity index on the full 768-dim embeddings (more precise than the PCA-reduced ones)
    print("Computing similarity index...")
    fob.compute_similarity(dataset, embeddings=embeddings, brain_key="dinov2_sim", backend="sklearn")
    print("Done.")

    if LAUNCH_APP:
        session = fo.launch_app(dataset, port=APP_PORT, remote=True)
        session.wait(-1)

# %%
