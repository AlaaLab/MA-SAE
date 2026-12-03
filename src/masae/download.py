#!/usr/bin/env python3
"""Download models, the SAE training corpus, VLFeedback and the benchmarks into ``paths.DATA_ROOT``.

Needs network access; re-running skips anything already present.

Usage:
    python -m masae.download --summary      # report what is present
    python -m masae.download --stage1       # models + LLaVA-Instruct + COCO train2014
    python -m masae.download                # everything
"""

import os
import sys
import argparse
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from masae.paths import COCO_SYNONYMS, DATA_ROOT

DATA_DIR = str(DATA_ROOT)
MODEL_DIR = os.path.join(DATA_DIR, "models")
DATASET_DIR = os.path.join(DATA_DIR, "datasets")
BENCHMARK_DIR = os.path.join(DATA_DIR, "benchmarks")
HF_HOME = os.path.join(DATA_DIR, "hf_cache")

# ---- Models ----
LLAVA_MODEL_ID = "liuhaotian/llava-v1.5-7b"
LLAVA_13B_MODEL_ID = "liuhaotian/llava-v1.5-13b"
CLIP_MODEL_ID = "openai/clip-vit-large-patch14-336"
# Separate CLIP used only to score SAE features.
CLIP_EVAL_MODEL_ID = "openai/clip-vit-base-patch32"
# The original release (loaded with trust_remote_code), not the ``-hf`` port.
INTERNVL3_8B_MODEL_ID = "OpenGVLab/InternVL3-8B"

# ---- SAE training corpus ----
LLAVA_INSTRUCT_ID = "liuhaotian/LLaVA-Instruct-150K"

# ---- Stage 2 preference data ----
VLFEEDBACK_ID = "MMInstruction/VLFeedback"   # Silkie (Li et al., 2023)

# ---- Benchmarks ----
AMBER_GITHUB_URL = "https://github.com/junyangwang0410/AMBER.git"
AMBER_IMAGES_GDRIVE_ID = "1MaCHgtupcZUjf007anNl4_MV0o4DjXvl"

COCO_TRAIN2014_URL = "http://images.cocodataset.org/zips/train2014.zip"
COCO_VAL2014_URL = "http://images.cocodataset.org/zips/val2014.zip"
COCO_ANNOTATIONS_URL = \
    "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
CHAIR_SYNONYMS_URL = (
    "https://raw.githubusercontent.com/LisaAnne/Hallucination/"
    "d0e65fefe9d780a641126b4eccdb003ca99a4858/data/synonyms.txt")


def setup_dirs():
    for d in [DATA_DIR, MODEL_DIR, DATASET_DIR, BENCHMARK_DIR, HF_HOME]:
        Path(d).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = HF_HOME


def get_dir_size(path):
    try:
        result = subprocess.run(["du", "-sh", path],
                                capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            return result.stdout.strip().split()[0]
    except Exception:
        pass
    return "unknown"


def is_downloaded(path, min_files=1):
    """True if *path* exists and holds at least *min_files* visible entries."""
    if not os.path.exists(path):
        return False
    if os.path.isfile(path):
        return True
    try:
        count = sum(1 for f in os.listdir(path) if not f.startswith('.'))
        return count >= min_files
    except Exception:
        return False


def gdrive_download(file_id, save_path, label=None):
    label = label or file_id
    if os.path.exists(save_path):
        size = get_dir_size(save_path) if os.path.isdir(save_path) else "exists"
        print(f"  [skip] {label} already exists ({size})")
        return True

    print(f"  -> Downloading {label} from Google Drive ...")
    try:
        import gdown
    except ImportError:
        print("  -> Installing gdown ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "gdown", "-q"],
                       check=True)
        import gdown

    try:
        gdown.download(f"https://drive.google.com/uc?id={file_id}",
                       save_path, quiet=False)
        print(f"  [ok] {label} downloaded")
        return True
    except Exception as e:
        print(f"  [FAIL] {label}: {e}")
        return False


def url_download(url, save_path, label=None):
    label = label or url
    if os.path.exists(save_path):
        print(f"  [skip] {label} already exists")
        return True
    try:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, save_path)
        print(f"  [ok] {label} downloaded")
        return True
    except Exception as e:
        print(f"  [FAIL] {label}: {e}")
        return False


def git_clone(url, save_path, label=None, min_files=2):
    label = label or url
    if is_downloaded(save_path, min_files=min_files):
        print(f"  [skip] {label} already exists ({get_dir_size(save_path)})")
        return True

    print(f"\n{'=' * 60}\nCloning {label}\n  URL:  {url}\n"
          f"  Save: {save_path}\n{'=' * 60}")
    try:
        subprocess.run(["git", "clone", "--depth", "1", url, save_path],
                       check=True)
        print(f"  [ok] {label} cloned ({get_dir_size(save_path)})")
        return True
    except Exception as e:
        print(f"  [FAIL] {label}: {e}")
        return False


def hf_download(repo_id, save_path, repo_type="model", label=None,
                min_files=2, allow_patterns=None):
    """Snapshot a Hugging Face Hub repo into *save_path*."""
    label = label or repo_id
    if is_downloaded(save_path, min_files=min_files):
        print(f"  [skip] {label} already exists ({get_dir_size(save_path)})")
        return True

    print(f"\n{'=' * 60}\nDownloading {label}\n"
          f"  Repo: {repo_id}  (type={repo_type})\n"
          f"  Save: {save_path}\n{'=' * 60}")
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type if repo_type != "model" else None,
            local_dir=save_path,
            allow_patterns=allow_patterns,
        )
        print(f"  [ok] {label} downloaded ({get_dir_size(save_path)})")
        return True
    except Exception as e:
        print(f"  [FAIL] {label}: {e}")
        return False


def _download_and_unzip(url, save_dir, zip_name, target_dir, label,
                        min_files=100):
    """Fetch a zip with resumable wget, extract it, then delete the zip."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    if is_downloaded(target_dir, min_files=min_files):
        print(f"  [skip] {label} already exists ({get_dir_size(target_dir)})")
        return True

    print(f"\n{'=' * 60}\nDownloading {label}\n  URL:  {url}\n"
          f"  Save: {save_dir}\n{'=' * 60}")
    zip_path = os.path.join(save_dir, zip_name)
    try:
        if not os.path.exists(zip_path):
            # -c so an interrupted transfer resumes instead of restarting.
            subprocess.run(["wget", "-c", "-q", "--show-progress",
                            url, "-O", zip_path], check=True)
        else:
            print(f"  -> {zip_name} already present, skipping download")

        if not is_downloaded(target_dir, min_files=min_files):
            print("  -> Unzipping ...")
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(save_dir)

        if os.path.exists(zip_path) and is_downloaded(target_dir,
                                                     min_files=min_files):
            os.remove(zip_path)
            print(f"  -> Removed {zip_name} to save space")

        print(f"  [ok] {label} ready ({get_dir_size(target_dir)})")
        return True
    except Exception as e:
        print(f"  [FAIL] {label}: {e}")
        return False


def download_models():
    print("\n" + "=" * 60 + "\n  MODELS\n" + "=" * 60)
    ok = True
    ok &= hf_download(LLAVA_MODEL_ID,
                      os.path.join(MODEL_DIR, "llava-v1.5-7b"),
                      label="LLaVA-1.5-7B (~14 GB)")
    ok &= hf_download(LLAVA_13B_MODEL_ID,
                      os.path.join(MODEL_DIR, "llava-v1.5-13b"),
                      label="LLaVA-1.5-13B (~26 GB)")
    ok &= hf_download(CLIP_MODEL_ID,
                      os.path.join(MODEL_DIR, "clip-vit-large-patch14-336"),
                      label="CLIP ViT-L/14-336, LLaVA's tower (~1.7 GB)")
    ok &= hf_download(CLIP_EVAL_MODEL_ID,
                      os.path.join(MODEL_DIR, "clip-vit-base-patch32"),
                      label="CLIP ViT-B/32, scoring only (~600 MB)")
    ok &= hf_download(INTERNVL3_8B_MODEL_ID,
                      os.path.join(MODEL_DIR, "internvl3-8b"),
                      label="InternVL3-8B (~16 GB)")
    return ok


def download_corpora():
    """LLaVA-Instruct-150K, the SAE training corpus."""
    print("\n" + "=" * 60 + "\n  SAE TRAINING CORPUS\n" + "=" * 60)
    return hf_download(LLAVA_INSTRUCT_ID,
                       os.path.join(DATASET_DIR, "llava-instruct-150k"),
                       repo_type="dataset",
                       label="LLaVA-Instruct-150K (~80 MB)")


def download_coco_train2014():
    """COCO train2014: the images behind the llava-instruct corpus."""
    print("\n" + "=" * 60 + "\n  COCO TRAIN2014\n" + "=" * 60)
    coco_dir = os.path.join(BENCHMARK_DIR, "coco")
    return _download_and_unzip(
        COCO_TRAIN2014_URL, coco_dir, "train2014.zip",
        os.path.join(coco_dir, "train2014"),
        "COCO train2014 images (~13 GB)")


def download_preference_data():
    print("\n" + "=" * 60 + "\n  STAGE 2 PREFERENCE DATA\n" + "=" * 60)
    return hf_download(VLFEEDBACK_ID,
                       os.path.join(DATASET_DIR, "vlfeedback"),
                       repo_type="dataset",
                       label="VLFeedback (Silkie preference data)")


def download_benchmarks():
    print("\n" + "=" * 60 + "\n  EVALUATION BENCHMARKS\n" + "=" * 60)
    ok = True
    coco_dir = os.path.join(BENCHMARK_DIR, "coco")

    ok &= _download_and_unzip(
        COCO_VAL2014_URL, coco_dir, "val2014.zip",
        os.path.join(coco_dir, "val2014"),
        "COCO val2014 images (~6 GB)")
    # Annotations drive CHAIR / Object HalBench scoring.
    ok &= _download_and_unzip(
        COCO_ANNOTATIONS_URL, coco_dir, "annotations_trainval2014.zip",
        os.path.join(coco_dir, "annotations"),
        "COCO annotations (~250 MB)", min_files=1)
    ok &= url_download(CHAIR_SYNONYMS_URL, str(COCO_SYNONYMS),
                       label="CHAIR synonym list")

    amber_dir = os.path.join(BENCHMARK_DIR, "amber")
    ok &= git_clone(AMBER_GITHUB_URL, amber_dir,
                    label="AMBER hallucination benchmark")
    # AMBER images live on Google Drive, not in the git repo.
    amber_image_dir = os.path.join(amber_dir, "image")
    if not is_downloaded(amber_image_dir, min_files=10):
        zip_path = os.path.join(amber_dir, "amber_images.zip")
        ok &= gdrive_download(AMBER_IMAGES_GDRIVE_ID, zip_path,
                              label="AMBER images")
        if os.path.exists(zip_path):
            print("  -> Unzipping AMBER images ...")
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(amber_dir)
            os.remove(zip_path)
    else:
        print("  [skip] AMBER images already exist")

    return ok


ITEMS = [
    ("stage1", "LLaVA-1.5-7B", lambda: os.path.join(MODEL_DIR, "llava-v1.5-7b")),
    ("stage1", "CLIP ViT-L/14-336", lambda: os.path.join(MODEL_DIR, "clip-vit-large-patch14-336")),
    ("stage1", "LLaVA-Instruct-150K", lambda: os.path.join(DATASET_DIR, "llava-instruct-150k")),
    ("stage1", "COCO train2014", lambda: os.path.join(BENCHMARK_DIR, "coco", "train2014")),
    ("stage1", "CLIP ViT-B/32 (eval)", lambda: os.path.join(MODEL_DIR, "clip-vit-base-patch32")),
    ("opt", "LLaVA-1.5-13B", lambda: os.path.join(MODEL_DIR, "llava-v1.5-13b")),
    ("opt", "InternVL3-8B", lambda: os.path.join(MODEL_DIR, "internvl3-8b")),
    ("stage2", "VLFeedback", lambda: os.path.join(DATASET_DIR, "vlfeedback")),
    ("stage2", "COCO val2014", lambda: os.path.join(BENCHMARK_DIR, "coco", "val2014")),
    ("stage2", "COCO annotations", lambda: os.path.join(BENCHMARK_DIR, "coco", "annotations")),
    ("stage2", "CHAIR synonyms", lambda: str(COCO_SYNONYMS)),
    ("stage2", "AMBER", lambda: os.path.join(BENCHMARK_DIR, "amber")),
]

GROUP_LABELS = {
    "stage1": "Required for Stage 1",
    "opt": "Optional (other backbones)",
    "stage2": "Stage 2 only",
}


def print_summary():
    print("\n" + "=" * 60)
    print("Download summary")
    print("=" * 60)
    print(f"\n  Data root : {DATA_DIR}")
    print(f"  Total size: {get_dir_size(DATA_DIR)}")

    missing_stage1 = 0
    for group in ("stage1", "opt", "stage2"):
        print(f"\n  {GROUP_LABELS[group]}:")
        for g, name, path_fn in ITEMS:
            if g != group:
                continue
            path = path_fn()
            if is_downloaded(path):
                print(f"    [ok]      {name:<22s} {get_dir_size(path):>8s}")
            else:
                print(f"    [MISSING] {name:<22s} {'':>8s}  {path}")
                if group == "stage1":
                    missing_stage1 += 1

    if missing_stage1:
        print(f"\n  {missing_stage1} Stage-1 item(s) missing; extraction will fail.")
    else:
        print("\n  All Stage-1 inputs present.")
    print()


def main():
    p = argparse.ArgumentParser(
        description="Download models, corpora, and benchmarks")
    p.add_argument("--models", action="store_true",
                   help="Backbones + CLIP towers")
    p.add_argument("--corpora", action="store_true",
                   help="SAE training corpus (LLaVA-Instruct-150K)")
    p.add_argument("--coco-train", action="store_true",
                   help="COCO train2014 images (~13 GB), needed by the "
                        "llava-instruct corpus")
    p.add_argument("--preference-data", action="store_true",
                   help="Stage 2 preference data (VLFeedback)")
    p.add_argument("--benchmarks", action="store_true",
                   help="Stage 2 evaluation benchmarks")
    p.add_argument("--stage1", action="store_true",
                   help="Everything Stage 1 needs: models + corpora + "
                        "COCO train2014")
    p.add_argument("--summary", action="store_true",
                   help="Report what is present and exit")
    args = p.parse_args()

    print("=" * 60)
    print("masae download")
    print("=" * 60)
    print(f"  Data root: {DATA_DIR}")
    print("  Existing downloads are skipped; re-running is safe.")
    print()

    setup_dirs()

    if args.summary:
        print_summary()
        return

    specific = (args.models or args.corpora or args.coco_train
                or args.preference_data or args.benchmarks or args.stage1)
    stage1 = args.stage1 or not specific

    ok = True
    if stage1 or args.models:
        ok &= download_models()
    if stage1 or args.corpora:
        ok &= download_corpora()
    if stage1 or args.coco_train:
        ok &= download_coco_train2014()
    if not specific or args.preference_data:
        ok &= download_preference_data()
    if not specific or args.benchmarks:
        ok &= download_benchmarks()

    print_summary()

    if ok:
        print("All requested downloads complete.")
    else:
        print("Some downloads failed; see errors above.")
        print("Re-running is safe -- completed downloads are skipped.")
        sys.exit(1)


if __name__ == "__main__":
    main()
