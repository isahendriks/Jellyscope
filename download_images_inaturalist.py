"""
Download the best-scoring iNaturalist photos per taxon, for training an RGB -> Jellyscope image translator.

Each candidate photo (licence-filtered, wild, not annotated "dead") is scored by CLIP on three criteria:
  1. photography method   in-situ underwater  |  microscopy  |  other (beach, hand, jar, aquarium, net ...)
  2. single organism      one animal in frame vs. several / a swarm / a crowded sample
  3. alive in the water   living, swimming    vs. dead, preserved, stained, out of the water
Each criterion is its own softmax over its own prompts, and
    score = P(method) * P(single) * P(alive)
Each photo is assigned to whichever allowed method (underwater or microscopy) is more likely. ALL available
photos are scored first; then the top --n per (taxon, method) are downloaded at original resolution.

Setup:   pip install requests pillow torch transformers
Run:     python download_images_inaturalist.py                      (top 100 per taxon and method)
         python download_images_inaturalist.py --n 100 --out inat_images --taxa copepoda calanus
         python download_images_inaturalist.py --select-only        (re-rank / re-download, no new scoring)

Output:  <out>/<class>/underwater/inat_obs<obs_id>_photo<photo_id>.<ext>   selected in-situ underwater photos
         <out>/<class>/microscopy/inat_obs<obs_id>_photo<photo_id>.<ext>   selected microscopy photos
         <out>/<class>/scores.csv      every photo scored, with full attribution and scores (resumable cache)
         <out>/attribution.csv         one row per downloaded image across all classes (TASL + changes column)
The file name alone backtraces to iNaturalist:
         https://www.inaturalist.org/observations/<obs_id>   and   https://www.inaturalist.org/photos/<photo_id>
"""
import argparse, csv, datetime, io, os, shutil, time
import requests
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

API = "https://api.inaturalist.org/v1"
LICENSES = ["cc0", "cc-by", "cc-by-nc"]          # add "cc-by-sa", "cc-by-nc-sa" if you need more images
LICENSE_URLS = {
    "cc0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "cc-by": "https://creativecommons.org/licenses/by/4.0/",
    "cc-by-nc": "https://creativecommons.org/licenses/by-nc/4.0/",
    "cc-by-sa": "https://creativecommons.org/licenses/by-sa/4.0/",
    "cc-by-nc-sa": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
}
LIFE_STAGE_TERM, LARVA_VALUE = 1, 6               # iNat annotation: Life Stage = Larva
ALIVE_DEAD_TERM, DEAD_VALUE = 17, 19              # iNat annotation: Alive or Dead = Dead

# (output folder, iNat taxon name, rank, extra filters)
TAXA = [
    ("copepoda",         "Copepoda",         "subclass", {"exclude": ["Calanus", "Centropages", "Siphonostomatoida"]}),
    ("calanus",          "Calanus",          "genus",    {}),
    ("centropages",      "Centropages",      "genus",    {}),
    ("labridae",         "Labridae",         "family",   {}),
    ("gobiidae",         "Gobiidae",         "family",   {}),
    ("mnemiopsis",       "Mnemiopsis",       "genus",    {"larva": False}),
    ("mnemiopsis_larva", "Mnemiopsis",       "genus",    {"larva": True}),
    ("pleurobrachia",    "Pleurobrachia",    "genus",    {}),
    ("beroe",            "Beroe",            "genus",    {}),
    ("oikopleura",       "Oikopleura",       "genus",    {}),
    ("chaetognatha",     "Chaetognatha",     "phylum",   {}),
    ("penilia",          "Penilia",          "genus",    {}),
    ("amphipoda",        "Amphipoda",        "order",    {}),
    ("palaemon_elegans", "Palaemon elegans", "species",  {}),
]

# ---- CLIP prompts. Each criterion is scored with its own softmax. Edit to taste. ----
METHODS = ["underwater", "microscopy"]            # allowed methods = output sub-folders
METHOD_PROMPTS = {
    "underwater": [
        "an underwater photo of a marine animal in the open sea",
        "an underwater macro photo of a small creature floating in the water column",
        "a photo taken by a scuba diver of an animal swimming in the ocean",
    ],
    "microscopy": [
        "a microscope image of a small transparent plankton organism",
        "a light micrograph of zooplankton in a drop of water",
        "a stereo microscope photo of a tiny aquatic animal",
        "a brightfield microscope image of a tiny animal on a pale background",
        "a photo taken through a microscope eyepiece",
    ],
    "other": [                                    # everything we do not want
        "a photo of an animal lying on a beach, rock or sand out of the water",
        "a photo of an animal held in a person's hand",
        "a photo of an animal in a bucket, tray, jar or plastic container",
        "a photo of an animal in an aquarium tank",
        "a photo of a fish caught on a fishing line or in a net",
        "a photo of an animal on a table or a ruler",
        "a drawing, diagram or screenshot",
        "a photo of the sea taken from above the water surface, from a pier, boat or shore",
        "a photo of an animal in shallow water seen from above the surface",
    ],
}
# Keep these short and symmetric: wordier negatives ("a crowded plankton sample ...") matched every
# microscopy image and pushed P(single) to ~0 even for clean single-animal shots.
SINGLE_POS = ["a photo of exactly one animal"]
SINGLE_NEG = ["a photo of two or more animals"]
ALIVE_POS = [
    "a living animal swimming in water",
    "a live, healthy, intact organism in the water",
]
ALIVE_NEG = [
    "a dead animal",
    "a preserved specimen in alcohol or formalin",
    "a stained, fixed or damaged specimen",
    "an animal out of the water",
]

MAX_PHOTOS_PER_OBS = 2       # cap per observation within one selection, keeps the set diverse
API_PAUSE = 1.0              # iNat asks for <= ~1 API request per second
IMG_PAUSE = 0.2
BATCH = 32                   # CLIP batch size

SCORE_COLS = ["obs_id", "photo_id", "taxon", "observed_on", "photographer", "user_login", "license",
              "attribution", "observation_url", "photo_page_url", "photo_url", "method",
              "p_underwater", "p_microscopy", "p_other", "p_single", "p_alive", "score", "scored_date"]
ATT_COLS = ["class", "method", "file", "rank", "score", "taxon", "obs_id", "photo_id", "photographer",
            "user_login", "license", "license_url", "attribution", "observation_url", "photo_page_url",
            "photo_url", "observed_on", "download_date", "modifications"]


def get(url, **params):
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, timeout=30,
                             headers={"User-Agent": "Jellyscope-research-dataset (Lund University)"})
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()
    raise RuntimeError(f"GET failed: {url}")


def taxon_id(name, rank=None):
    q = {"q": name, "is_active": "true", "per_page": 30}
    if rank:
        q["rank"] = rank
    for t in get(f"{API}/taxa", **q).json()["results"]:
        if t["name"].lower() == name.lower():
            return t["id"]
    raise ValueError(f"No exact iNat match for {name} ({rank})")


def file_stem(obs_id, photo_id):
    return f"inat_obs{obs_id}_photo{photo_id}"


class Scorer:
    def __init__(self, model_name="openai/clip-vit-large-patch14"):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.dev).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name)
        self.method_names = list(METHOD_PROMPTS)
        self.method_slices, prompts, i = {}, [], 0
        for m in self.method_names:
            self.method_slices[m] = slice(i, i + len(METHOD_PROMPTS[m]))
            prompts += METHOD_PROMPTS[m]; i += len(METHOD_PROMPTS[m])
        self.t_method = self._text(prompts)
        self.t_single = self._text(SINGLE_POS + SINGLE_NEG)
        self.t_alive = self._text(ALIVE_POS + ALIVE_NEG)

    @staticmethod
    def _feat(x):
        if not torch.is_tensor(x):                 # newer transformers return a model output object
            x = x.pooler_output
        return x / x.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def _text(self, prompts):
        inp = self.proc(text=prompts, return_tensors="pt", padding=True).to(self.dev)
        return self._feat(self.model.get_text_features(**inp))

    @torch.no_grad()
    def score(self, imgs):
        inp = self.proc(images=imgs, return_tensors="pt").to(self.dev)
        f = self._feat(self.model.get_image_features(**inp))
        s = self.model.logit_scale.exp()
        pm = (s * f @ self.t_method.T).softmax(-1)
        p_single = (s * f @ self.t_single.T).softmax(-1)[:, :len(SINGLE_POS)].sum(-1)
        p_alive = (s * f @ self.t_alive.T).softmax(-1)[:, :len(ALIVE_POS)].sum(-1)
        out = []
        for b in range(len(imgs)):
            p = {m: pm[b, self.method_slices[m]].sum().item() for m in self.method_names}
            method = max(METHODS, key=lambda m: p[m])
            sc = p[method] * p_single[b].item() * p_alive[b].item()
            out.append(dict(method=method, p_underwater=p["underwater"], p_microscopy=p["microscopy"],
                            p_other=p["other"], p_single=p_single[b].item(), p_alive=p_alive[b].item(), score=sc))
        return out


def is_annotated_dead(obs):
    for a in obs.get("annotations") or []:
        if a.get("controlled_attribute_id") == ALIVE_DEAD_TERM and a.get("controlled_value_id") == DEAD_VALUE:
            return True
    return False


def iter_photos(name, rank, opts, quality, max_pages):
    """Yield (obs, photo) for every licence-OK photo of the taxon, newest first, across all pages."""
    tid = taxon_id(name, rank); time.sleep(API_PAUSE)
    params = {"taxon_id": tid, "photo_license": ",".join(LICENSES), "quality_grade": quality,
              "captive": "false", "photos": "true", "per_page": 200, "order_by": "id", "order": "desc"}
    if opts.get("exclude"):
        ex = []
        for e in opts["exclude"]:
            ex.append(str(taxon_id(e))); time.sleep(API_PAUSE)
        params["without_taxon_id"] = ",".join(ex)
    if opts.get("larva") is True:
        params.update(term_id=LIFE_STAGE_TERM, term_value_id=LARVA_VALUE)
    elif opts.get("larva") is False:
        params.update(term_id=LIFE_STAGE_TERM, without_term_value_id=LARVA_VALUE)

    id_below, page = None, 0
    while max_pages is None or page < max_pages:
        p = dict(params)
        if id_below:
            p["id_below"] = id_below
        data = get(f"{API}/observations", **p).json(); time.sleep(API_PAUSE)
        res = data["results"]
        if page == 0:
            print(f"  taxon_id={tid}: {data.get('total_results', '?')} observations match")
        if not res:
            break
        page += 1
        id_below = res[-1]["id"]
        for obs in res:
            if is_annotated_dead(obs):
                continue
            for ph in obs.get("photos", []):
                if ph.get("license_code") in LICENSES:
                    yield obs, ph


def read_scores(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def score_taxon(scorer, name, rank, opts, a, scores_path):
    done = {r["photo_id"] for r in read_scores(scores_path)}
    new = not os.path.exists(scores_path)
    f = open(scores_path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=SCORE_COLS)
    if new:
        w.writeheader()
    today = datetime.date.today().isoformat()
    batch_meta, batch_img = [], []

    def flush():
        if not batch_img:
            return
        for meta, sc in zip(batch_meta, scorer.score(batch_img)):
            meta.update({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in sc.items()})
            w.writerow(meta)
        f.flush()
        print(f"  scored {len(done)} photos")
        batch_meta.clear(); batch_img.clear()

    for obs, ph in iter_photos(name, rank, opts, a.quality, a.max_pages):
        pid = str(ph["id"])
        if pid in done:
            continue
        try:
            img = Image.open(io.BytesIO(get(ph["url"].replace("square", "medium")).content)).convert("RGB")
        except Exception as e:
            print("  skip (download error):", e); continue
        time.sleep(IMG_PAUSE)
        user = obs.get("user") or {}
        batch_meta.append({
            "obs_id": obs["id"], "photo_id": pid, "taxon": (obs.get("taxon") or {}).get("name", name),
            "observed_on": obs.get("observed_on") or "", "photographer": user.get("name") or user.get("login", ""),
            "user_login": user.get("login", ""), "license": ph["license_code"],
            "attribution": ph.get("attribution", ""),
            "observation_url": f"https://www.inaturalist.org/observations/{obs['id']}",
            "photo_page_url": f"https://www.inaturalist.org/photos/{pid}",
            "photo_url": ph["url"].replace("square", "original"), "scored_date": today})
        batch_img.append(img)
        done.add(pid)
        if len(batch_img) >= BATCH:
            flush()
    flush()
    f.close()


def select_and_download(folder, a, scores_path):
    rows = read_scores(scores_path)
    for method in METHODS:
        cands = sorted((r for r in rows if r["method"] == method and float(r["score"]) >= a.min_score),
                       key=lambda r: float(r["score"]), reverse=True)
        per_obs, per_user, picked, seen = {}, {}, [], set()
        for r in cands:
            if len(picked) >= a.n:
                break
            if per_obs.get(r["obs_id"], 0) >= MAX_PHOTOS_PER_OBS:
                continue
            user = r["user_login"] or r["photographer"]
            if a.max_per_user and per_user.get(user, 0) >= a.max_per_user:
                continue
            fingerprint = tuple(r[k] for k in ("p_underwater", "p_microscopy", "p_other", "p_single", "p_alive"))
            if fingerprint in seen:              # identical CLIP output = same picture uploaded twice
                continue
            seen.add(fingerprint)
            per_obs[r["obs_id"]] = per_obs.get(r["obs_id"], 0) + 1
            per_user[user] = per_user.get(user, 0) + 1
            picked.append(r)

        mdir = f"{a.out}/{folder}/{method}"
        os.makedirs(mdir, exist_ok=True)
        keep_stems = {file_stem(r["obs_id"], r["photo_id"]) for r in picked}
        for fn in os.listdir(mdir):              # images that dropped out of the top N after re-scoring
            if os.path.isfile(f"{mdir}/{fn}") and os.path.splitext(fn)[0] not in keep_stems:
                os.makedirs(f"{mdir}/_deselected", exist_ok=True)
                shutil.move(f"{mdir}/{fn}", f"{mdir}/_deselected/{fn}")

        existing = {os.path.splitext(fn)[0]: fn for fn in os.listdir(mdir)}
        for r in picked:
            stem = file_stem(r["obs_id"], r["photo_id"])
            if stem in existing:
                continue
            try:
                data = get(r["photo_url"]).content
            except Exception as e:
                print("  skip (original download error):", e); continue
            time.sleep(IMG_PAUSE)
            ext = os.path.splitext(r["photo_url"].split("?")[0])[1].lower() or ".jpg"
            with open(f"{mdir}/{stem}{ext}", "wb") as fh:
                fh.write(data)
        print(f"  [{folder}/{method}] {len(picked)} selected of {len(cands)} candidates"
              + (f", score range {picked[-1]['score']}-{picked[0]['score']}" if picked else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="images to download per taxon AND per method")
    ap.add_argument("--out", default="inat_images")
    ap.add_argument("--taxa", nargs="*", help="only these output folders (default: all in TAXA)")
    ap.add_argument("--quality", default="research", help='"research" or "research,needs_id" for more images')
    ap.add_argument("--max-pages", type=int, default=None, help="cap API pages (200 obs each); default: all")
    ap.add_argument("--min-score", type=float, default=0.0, help="optional floor; ranking alone decides by default")
    ap.add_argument("--max-per-user", type=int, default=15,
                    help="max photos per photographer per (taxon, method) folder, for setup diversity; 0 = no cap")
    ap.add_argument("--select-only", action="store_true", help="skip scoring, only rank existing scores.csv")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    scorer = None if a.select_only else Scorer()
    taxa = [t for t in TAXA if not a.taxa or t[0] in a.taxa]

    for folder, name, rank, opts in taxa:
        print(f"[{folder}] {name} ({rank})")
        os.makedirs(f"{a.out}/{folder}", exist_ok=True)
        scores_path = f"{a.out}/{folder}/scores.csv"
        if scorer:
            score_taxon(scorer, name, rank, opts, a, scores_path)
        select_and_download(folder, a, scores_path)

    # Rebuild the global attribution table from what is on disk for every class (also those not run now).
    rows = []
    for folder, *_ in TAXA:
        sp = f"{a.out}/{folder}/scores.csv"
        if not os.path.exists(sp):
            continue
        by_stem = {file_stem(r["obs_id"], r["photo_id"]): r for r in read_scores(sp)}
        for method in METHODS:
            mdir = f"{a.out}/{folder}/{method}"
            if not os.path.isdir(mdir):
                continue
            files = sorted((fn for fn in os.listdir(mdir) if os.path.isfile(f"{mdir}/{fn}")),
                           key=lambda fn: -float(by_stem.get(os.path.splitext(fn)[0], {}).get("score", 0)))
            for i, fn in enumerate(files, 1):
                r = by_stem.get(os.path.splitext(fn)[0])
                if r is None:
                    continue
                rows.append({**{k: r[k] for k in ATT_COLS if k in r}, "class": folder, "method": method,
                             "file": f"{folder}/{method}/{fn}", "rank": i,
                             "license_url": LICENSE_URLS.get(r["license"], ""),
                             "download_date": datetime.datetime.fromtimestamp(
                                 os.path.getmtime(f"{mdir}/{fn}")).date().isoformat(),
                             "modifications": "none"})
    with open(f"{a.out}/attribution.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ATT_COLS)
        w.writeheader(); w.writerows(rows)
    print(f"Done. {len(rows)} images in {a.out}/attribution.csv. "
          "Review by eye before training; CLIP screening is not perfect.")


if __name__ == "__main__":
    main()
