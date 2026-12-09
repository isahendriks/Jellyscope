#%%### PACKAGES ###
"""
Saved views in the ft2 FiftyOne dataset for the next labelling round (App: 'saved views' menu above the grid).

    audit NN - <group>     AUDIT_SIZE random crops per predicted group (the same ones every time: fixed seed).
                           Label EVERY crop, also the ones the model got right, and give the whole view the tag 'test'
                           (select all -> tag): an honest test set, and the real precision of each group in the counts.
                           Crops that are already labelled only need checking (the label stays theirs).
    todo - tbd             crops tagged 'tbd' / 'tbd - X' that are still waiting
    todo - <group>, unlabelled    predicted groups that have hardly been looked at (LOOK_AT), least certain first
    todo - debris-like <group>    unlabelled crops of DEBRIS_LIKE groups, lowest p_organism first (debris that looks
                                  like an organism: the weakest point of the model)

The labels are read with merge_labels.py (run it first, and again afterwards: it prints the audit progress).
Needs fiftyone 1.22.1 (the Pipeline_development .venv).
"""
import os
import pandas as pd
import fiftyone as fo
from fiftyone import ViewField as F

#%%### SETTINGS ###

DATASET_NAME = "jellyscope_debris_filter_ft2"
FT1_DATASET = "jellyscope_debris_filter_ft1"
AUDIT_SIZE = 40
SEED = 51
LOOK_AT = ["tentacle", "barnacle exuviae"]
DEBRIS_LIKE = ["Copepoda", "Oikopleura"]
TODO_SIZE = 200                    # crops per 'todo' view

#%%### VIEWS ###

dataset = fo.load_dataset(DATASET_NAME)
if "manual_label" not in dataset.get_field_schema():
    raise SystemExit("Run merge_labels.py first (it adds manual_label / manual_level)")

### Old views of this script are replaced (other saved views are left alone)
for name in dataset.list_saved_views():
    if name.startswith("audit ") or name.startswith("todo - "):
        dataset.delete_saved_view(name)

group_sizes = pd.Series(dataset.values("group_prediction.label")).value_counts()
for number, (group, size) in enumerate(group_sizes.items(), start=1):
    view = dataset.match(F("group_prediction.label") == group).take(AUDIT_SIZE, seed=SEED)
    dataset.save_view(f"audit {number:02d} - {group}", view,
                      description=f"{AUDIT_SIZE} random crops predicted {group} (of {size}): label all, tag 'test'")
    print(f"audit {number:02d} - {group:<17} {len(view)} crops (of {size}), {view.exists('manual_label').count()} already labelled")

tbd = dataset.match(F("manual_level") == "tbd").sort_by("manual_label.label")
dataset.save_view("todo - tbd", tbd, description="tbd / tbd - X crops still waiting")
print(f"todo - tbd: {len(tbd)} crops")

unlabelled = dataset.match(~F("manual_label").exists() & (F("manual_level") != "tbd"))
for group in LOOK_AT:
    view = unlabelled.match(F("group_prediction.label") == group).sort_by("group_prediction.confidence").limit(TODO_SIZE)
    dataset.save_view(f"todo - {group}, unlabelled", view, description=f"predicted {group}, not labelled, least certain first")
    print(f"todo - {group}, unlabelled: {len(view)} crops")
for group in DEBRIS_LIKE:
    view = unlabelled.match(F("group_prediction.label") == group).sort_by("p_organism").limit(TODO_SIZE)
    dataset.save_view(f"todo - debris-like {group}", view, description=f"predicted {group}, not labelled, lowest p_organism first")
    print(f"todo - debris-like {group}: {len(view)} crops")

### tbd crops of ft1 that the ft2 debris filter did not keep: only in the ft1 dataset
ft1 = fo.load_dataset(FT1_DATASET)
kept = set(dataset.values("original_filepath"))
ft1_tbd = ft1.match_tags([t for t in ft1.distinct("tags") if t.lower().startswith("tbd")])
ft1_only = ft1_tbd.select([i for i, p in zip(ft1_tbd.values("id"), ft1_tbd.values("original_filepath")) if p not in kept])
if len(ft1_only):
    ft1.save_view("todo - tbd (not in ft2)", ft1_only, overwrite=True, description="tbd crops the ft2 filter did not keep")
    print(f"'{FT1_DATASET}': todo - tbd (not in ft2): {len(ft1_only)} crops")
print("Reload the App (F5) and open the 'saved views' menu")

# %%
