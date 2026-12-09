#%%### PACKAGES ###
"""
Merges the labels of the ft1 and ft2 FiftyOne datasets (and the v1 Observation / Debris tags) into one label per crop,
and prints an overview of the labelling status. Re-run it after labelling more.

Merge rules, per crop (matched on the raw crop file, original_filepath):
    - tags are written as in ft1 / TAXONOMY (TAG_RENAME: 'snail - single' -> 'snail_single', 'penilia' -> 'Penilia', ...)
    - ft2 is newer and wins, EXCEPT when its tag is only the group of the ft1 species (ft2 'oikopleura' on a crop ft1
      calls 'oikopleura - full'): then the more specific ft1 tag is kept
    - ft2 'tbd' (plain): no label any more, even if ft1 had one (you were no longer sure)
    - several organism tags on one crop: of one group -> the group level; of different groups -> conflict (no label)
    - organism and debris tags on one crop -> conflict
    - only a v1 tag: organism / debris, no group

Output:
    <RUN_FOLDER>\merged_labels.csv   one row per labelled crop: label, level (species / group / tbd / debris), group,
                                     organism, source, the raw ft1 / ft2 tags, test tag, in_ft2_dataset
    ft2 + NEWER_DATASETS             fields manual_label, manual_group, manual_level, manual_source, manual_organism,
                                     audit, group_correct, label_correct (sidebar 'manual labels'). The newer datasets
                                     also get one clean tag per crop (label + 'test'), and are read as the newest labels:
                                     re-tag a crop there and that tag wins
Label datasets, oldest first: ft1, ft2, NEWER_DATASETS. source = where the label was set or last changed.
    overview                         per group and label: crops from ft1, new from ft2, total; how the current model
                                     (ft2) does on the crops labelled in ft2 only (never trained on)
Needs fiftyone 1.22.1 (the Pipeline_development .venv).
"""
import os
import collections

import numpy as np
import pandas as pd
import fiftyone as fo

#%%### SETTINGS ###

FT2_DATASET = "jellyscope_debris_filter_ft2"
FT1_DATASET = "jellyscope_debris_filter_ft1"
V1_DATASET = "jellyscope_debris_filter_v1"
RUN_FOLDER = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915\Debris_filter_ft2"
WRITE_TO_DATASET = True
### Newer runs' datasets (apply_debris_filter.py with a train_heads.py model), oldest first. They get the manual labels
### and one clean tag per crop (its label, plus 'test'), and they are read as the newest labels: tag on in the newest one
NEWER_DATASETS = ["jellyscope_debris_filter_ft2h2"]

### Taxonomy as in finetune_dinov2.py; PARENT_TAGS: tags that mean 'this group, species unknown'
TAXONOMY = {
    "Copepoda":   ["calanus", "centropages"],
    "Fish":       ["Labriidae", "gobiidae"],
    "Ctenophora": ["mnemiopsis", "mnemiopsis larvae", "pleurobrachia", "beroe"],
    "Snails":     ["snail_single", "snail_double"],
    "Oikopleura": ["oikopleura - full", "oikopleura - house"],
}
PARENT_TAGS = {"copepod": "Copepoda", "fish": "Fish", "ctenophore": "Ctenophora", "snail": "Snails", "oikopleura": "Oikopleura"}
### ft2 spellings -> the ft1 names (matched case-insensitively)
TAG_RENAME = {"snail - single": "snail_single", "snail - double": "snail_double", "barnacle excuvia": "barnacle exuviae",
              "lacelet": "lancelet", "luidia": "Luidia", "penilia": "Penilia", "labriidae": "Labriidae",
              "ctenophora": "ctenophore", "copepoda": "copepod"}
AUDIT_AS_TEST = True               # crops in the 'audit ...' saved views (make_label_views.py) are test crops
TEST_TAG, DEBRIS_PREFIX, TBD = "test", "debris", "tbd"
ORGANISM_TAG, DEBRIS_TAG = "Observation", "Debris"      # v1
DEBRIS_GROUP = "Debris"
MIN_CROPS = 40                     # finetune_dinov2.py: MIN_SPECIES_SAMPLES / MIN_GROUP_SAMPLES

#%%### MERGE ###

species_group = {s: g for g, members in TAXONOMY.items() for s in members}
known_names = {t.lower(): t for t in list(species_group) + list(PARENT_TAGS)}

def clean(tag):
    t = tag.strip()
    return TAG_RENAME.get(t.lower(), known_names.get(t.lower(), t))

def group_of(label):
    if label is None or label.lower().startswith(TBD):
        return None
    if label.lower().startswith(DEBRIS_PREFIX):
        return DEBRIS_GROUP
    return species_group.get(label) or PARENT_TAGS.get(label) or label      # else a group of its own (shrimp, crab, ...)

def resolve(tags):
    """(label, level) from the tags of one dataset; (None, 'conflict') / (None, None) if none."""
    tags = sorted({clean(t) for t in tags if t != TEST_TAG})
    if not tags:
        return None, None
    if tags == [TBD]:
        return TBD, "tbd"
    tags = [t for t in tags if t != TBD]
    debris = [t for t in tags if t.lower().startswith(DEBRIS_PREFIX)]
    tbd = [t for t in tags if t.lower().startswith(TBD)]
    organisms = [t for t in tags if t not in debris and t not in tbd]
    if debris and organisms:
        return None, "conflict"
    if debris:
        specific = [t for t in debris if t.lower() not in ("debris", "debris - tbd")]
        return (specific[0], "debris") if len(specific) == 1 else ("debris", "debris")
    if organisms:
        groups = {group_of(t) for t in organisms}
        if len(groups) > 1:
            return None, "conflict"
        g = groups.pop()
        if len(organisms) == 1:
            o = organisms[0]
            return o, ("species" if o in species_group else "group")
        return g, "group"                                            # several species of one group
    return tbd[0], "tbd"                                             # 'tbd - X': organism, waits for a taxonomist

short = lambda name: name.replace("jellyscope_debris_filter_", "")
ft2, ft1, v1 = fo.load_dataset(FT2_DATASET), fo.load_dataset(FT1_DATASET), fo.load_dataset(V1_DATASET)
### Label datasets, oldest first: ft1, ft2, then the newer runs' datasets (the labels copied there by this script, plus
### whatever you tag or re-tag there later)
label_datasets = [ft1, ft2] + [fo.load_dataset(n) for n in NEWER_DATASETS if n in fo.list_datasets()]
tags_of = {short(d.name): {p: t for p, t in zip(d.values("original_filepath"), d.values("tags")) if t} for d in label_datasets}
tags2 = tags_of["ft2"]
tagsv1 = {p: t for p, t in zip(v1.values("filepath"), v1.values("tags")) if t}
in_ft2 = set(ft2.values("original_filepath"))

rows = []
for path in sorted(set().union(*tags_of.values()) | set(tagsv1)):
    ### Fold oldest -> newest: a newer label wins, unless it only names the group of the species so far.
    ### source = the dataset where the label was set or last changed ('ft2 (changed ft1)'); 'ft2 = ft1': labelled the
    ### same in both. A newer dataset with the same label (the copied tag) leaves the source as it was.
    label, level, source = None, None, None
    for name, tags in tags_of.items():
        l, lev = resolve(tags.get(path, []))
        if l is None and lev != "conflict":
            continue                                                  # no tag in this dataset: keep the older label
        if source is None:
            label, level, source = l, lev, name
        elif (l, lev) == (label, level):
            if name == "ft2" and source == "ft1":
                source = "ft2 = ft1"
        elif lev == "group" and level == "species" and group_of(label) == group_of(l):
            if "agrees" not in source:
                source = f"{source} ({name} group agrees)"
        else:
            label, level, source = l, lev, f"{name} (changed {source.split(' ')[0]})"
    if source is None:
        v = tagsv1.get(path, [])
        if (ORGANISM_TAG in v) == (DEBRIS_TAG in v):
            continue                                                  # Unclear / both / test only
        label, level, source = None, "v1 only", "v1"
    organism = None if level in ("conflict", None) else (level != "debris")
    if level == "v1 only":
        organism = ORGANISM_TAG in tagsv1[path]
    if level == "tbd" and label == TBD:
        organism = None
    all_tags = [t for tags in tags_of.values() for t in tags.get(path, [])]
    rows.append(dict(original_filepath=path, label=label if label != TBD else None, level=level,
                     group=group_of(label) if level in ("species", "group", "debris") else None, organism=organism,
                     source=source, **{f"{name}_tags": "|".join(tags.get(path, [])) for name, tags in tags_of.items()},
                     test=TEST_TAG in all_tags, in_ft2_dataset=path in in_ft2))
merged = pd.DataFrame(rows)
### The audit crops (random per predicted group): an honest test set, never trained on
audit_paths = set()
for name in [v for v in ft2.list_saved_views() if v.startswith("audit ")]:
    audit_paths |= set(ft2.load_saved_view(name).values("original_filepath"))
merged["audit"] = merged["original_filepath"].isin(audit_paths)
if AUDIT_AS_TEST:
    merged["test"] = merged["test"] | merged["audit"]
print(f"Audit crops: {len(audit_paths)}, of which {int(merged['audit'].sum())} labelled"
      + (" -> test set" if AUDIT_AS_TEST else ""))
merged.to_csv(os.path.join(RUN_FOLDER, "merged_labels.csv"), index=False)
print(f"Saved {os.path.join(RUN_FOLDER, 'merged_labels.csv')}: {len(merged)} labelled crops")
print(merged["source"].value_counts().to_string())
print("\nLevel:")
print(merged["level"].value_counts().to_string())

### ft1 labels that ft2 changed (worth a look: corrections, or mistakes?)
changed = merged[merged["source"] == "ft2 (changed ft1)"]
print(f"\nft2 changed {len(changed)} ft1 labels:")
print(changed.groupby(["ft1_tags", "ft2_tags"]).size().sort_values(ascending=False).to_string())

#%%### OVERVIEW ###

lab = merged[merged["level"].isin(["species", "group", "debris"])]
lab = lab.assign(new_in_ft2=lab["source"] == "ft2")
table = lab.groupby(["group", "label", "level"]).agg(total=("label", "size"), from_ft2=("new_in_ft2", "sum")).reset_index()
group_total = lab.groupby("group").size()
table["group_total"] = table["group"].map(group_total)
table = table.sort_values(["group_total", "group", "level", "total"], ascending=[False, True, False, False])
print(f"\n=== Labels per group (organism groups / species need >= {MIN_CROPS} crops for a class of their own) ===")
for g, part in table.groupby("group", sort=False):
    flag = "" if group_total[g] >= MIN_CROPS else f"   < {MIN_CROPS}: no group class yet"
    print(f"\n{g}: {group_total[g]} crops{flag}")
    for r in part.itertuples():
        note = "" if r.level != "species" or r.total >= MIN_CROPS else f"   < {MIN_CROPS}: group level only"
        print(f"    {r.label:<22} {r.level:<8} {r.total:>5}  (+{r.from_ft2} new in ft2){note}")
tbd = merged[merged["level"] == "tbd"]
print(f"\nWaiting for a taxonomist ('tbd - X'): " + ", ".join(f"{k} {v}" for k, v in tbd["label"].value_counts().items()))
print(f"Plain 'tbd' / conflicts: {int((merged['level'] == 'tbd').sum() - len(tbd.dropna(subset=['label'])))} / "
      f"{int((merged['level'] == 'conflict').sum())}")

#%%### HOW THE CURRENT MODEL DOES ON THE NEW LABELS (never trained on) ###

pred = pd.DataFrame({"original_filepath": ft2.values("original_filepath"),
                     "predicted_group": ft2.values("group_prediction.label"), "novel": ft2.values("novel")
                     if "novel" in ft2.get_field_schema() else None})
new = merged[(merged["source"] == "ft2") & merged["group"].notna()].merge(pred, on="original_filepath")
new["right"] = new["predicted_group"] == new["group"]
print(f"\n=== The ft2 model on the {len(new)} crops labelled only in ft2 (an honest test: never trained on) ===")
print(f"group right: {new['right'].mean():.3f}")
summary = new.groupby("group").agg(crops=("right", "size"), group_right=("right", "mean"), novel=("novel", "mean"),
                                   mostly_predicted_as=("predicted_group", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().head(3).items())))
print(summary.round(2).sort_values("crops", ascending=False).to_string())

### Unlabelled crops per predicted group: where the labels are thin compared with what the model finds
labelled_paths = set(merged["original_filepath"])
pred["labelled"] = pred["original_filepath"].isin(labelled_paths)
cover = pred.groupby("predicted_group")["labelled"].agg(["size", "sum"]).rename(columns={"size": "crops kept", "sum": "labelled"})
cover["share labelled"] = (cover["labelled"] / cover["crops kept"]).round(3)
print("\n=== Kept crops (ft2) per predicted group and how many are labelled ===")
print(cover.sort_values("crops kept", ascending=False).to_string())

#%%### AUDIT PROGRESS (views from make_label_views.py) ###

audits = sorted(v for v in ft2.list_saved_views() if v.startswith("audit "))
if audits:
    labelled_or_tbd = set(merged["original_filepath"])
    print("\n=== Audit progress (random crops per predicted group): labelled / in the test set / crops; precision of the "
          "ft2 prediction ===")
    for name in audits:
        view = ft2.load_saved_view(name)
        part = merged[merged["original_filepath"].isin(view.values("original_filepath"))]
        group = name.split(" - ", 1)[1]
        done = part[part["group"].notna()]
        precision = f"{(done['group'] == group).mean():.2f}" if len(done) else "-"
        print(f"  {name:<28} {len(done):>3} / {int(done['test'].sum()):>3} / {len(view)}   precision {precision}")

#%%### WRITE TO THE DATASETS ###

### Older names of these fields (merge_labels.py before, enrich_fiftyone_dataset.py ground truth from ft1 / v1 only)
LEGACY_FIELDS = ["merged_label", "merged_group", "merged_level", "merged_source", "ground_truth", "ground_truth_group",
                 "ground_truth_organism", "organism_correct"]

def clean_tag(r):
    """The one tag that says the merged label of a crop (resolve() gives it back): None for conflicts / v1 only."""
    if r.level in ("species", "group", "debris") or (r.level == "tbd" and isinstance(r.label, str)):
        return r.label
    return TBD if r.level == "tbd" else None

def write_labels(dataset, copy_tags=False):
    """Manual labels on every crop of a dataset of kept crops (matched on original_filepath), sidebar 'manual labels':
        manual_label (Classification), manual_group, manual_level, manual_source, manual_organism, audit, and
        group_correct / label_correct (the model prediction against the manual label; None without one).
    copy_tags: give the crops without tags one clean tag (the label, plus 'test' for test crops), so you can see and
    correct them in this dataset; crops that already have tags (yours) are left alone."""
    import sys
    sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope")
    sys.path.insert(0, r"C:\Users\IsaH\Documents\Github\Jellyscope\Manuscript_Analysis")
    import enrich_fiftyone_dataset as enrich_module
    by_path = merged.set_index("original_filepath")
    paths = dataset.values("original_filepath")
    get = lambda col: [None if p not in by_path.index or pd.isna(by_path.at[p, col]) else by_path.at[p, col] for p in paths]
    label, group, level = get("label"), get("group"), get("level")
    label = [TBD if l is None and lev == "tbd" else l for l, lev in zip(label, level)]   # plain 'tbd': visible in the App too
    for name in LEGACY_FIELDS + ["manual_label"]:
        enrich_module.replace_field(dataset, name)
    dataset.set_values("manual_label", [fo.Classification(label=str(l)) if l is not None else None for l in label])
    dataset.set_values("manual_group", [None if g is None else str(g) for g in group])
    dataset.set_values("manual_level", [None if l is None else str(l) for l in level])
    dataset.set_values("manual_source", [None if s is None else str(s) for s in get("source")])
    dataset.set_values("manual_organism", [None if o is None else bool(o) for o in get("organism")])
    dataset.set_values("audit", [bool(by_path.at[p, "audit"]) if p in by_path.index else False for p in paths])

    ### Right / wrong per crop. group_prediction is the group head ('Debris' included in ft2h*); a debris crop without
    ### a Debris class counts as wrong (the filter kept it)
    schema = dataset.get_field_schema()
    if "group_prediction" in schema:
        pred_group = dataset.values("group_prediction.label")
        pred_label = dataset.values("prediction.label") if "prediction" in schema else pred_group
        group_ok = [None if g is None or pg is None else pg == g for g, pg in zip(group, pred_group)]
        label_ok = [None if ok is None else (pl == l if lev == "species" else ok)
                    for ok, pl, l, lev in zip(group_ok, pred_label, label, level)]
        dataset.set_values("group_correct", group_ok)
        dataset.set_values("label_correct", label_ok)

    copied = 0
    if copy_tags:
        clean_tags = {r.original_filepath: clean_tag(r) for r in merged.itertuples()}
        new_tags = []
        for p, old in zip(paths, dataset.values("tags")):
            tag = clean_tags.get(p)
            if old or tag is None:
                new_tags.append(old)
            else:
                new_tags.append([tag] + ([TEST_TAG] if by_path.at[p, "test"] else []))
                copied += 1
        dataset.set_values("tags", new_tags)
    for field in ["manual_label.label", "manual_group", "manual_level", "manual_source", "manual_organism", "audit",
                  "group_correct", "label_correct"]:
        if field.split(".")[0] in dataset.get_field_schema():
            dataset.create_index(field)
    enrich_module.set_sidebar(dataset)
    print(f"Written to '{dataset.name}': manual labels on {sum(l is not None for l in level)} of {len(paths)} crops"
          + (f", clean tags copied to {copied} crops" if copy_tags else "") + " -- reload the App (F5)")

if WRITE_TO_DATASET:
    write_labels(ft2)
    for name in NEWER_DATASETS:
        if name in fo.list_datasets():
            write_labels(fo.load_dataset(name), copy_tags=True)
        else:
            print(f"'{name}' does not exist (yet): run apply_debris_filter.py first")

# %%
