"""CHAIR (Rohrbach et al., 2018) for Object HalBench and MSCOCO, following the reference implementation with WordNet lemmatization."""

from __future__ import annotations

import json
import os
import random

from masae import paths

# Object HalBench samples 300 COCO val2014 images.
NUM_IMAGES = 300
SEED = 42

_LEMMATIZER = None


def _nltk():
    """Import nltk, fetching the tokenizer and WordNet data on first use."""
    global _LEMMATIZER
    import nltk

    if _LEMMATIZER is not None:
        return nltk

    missing = []
    for res in ("punkt_tab", "wordnet", "omw-1.4"):
        probe = f"tokenizers/{res}" if "punkt" in res else f"corpora/{res}"
        try:
            nltk.data.find(probe)
        except LookupError:
            if not nltk.download(res, quiet=True):
                missing.append(res)
    if missing:
        raise RuntimeError(
            f"NLTK data missing and not downloadable: {', '.join(missing)}. "
            f"Fetch it on a machine with network access: python -c \"import "
            f"nltk; [nltk.download(r) for r in {missing!r}]\"")

    _LEMMATIZER = nltk.wordnet.WordNetLemmatizer()
    return nltk


def _singularize(word):
    _nltk()
    return _LEMMATIZER.lemmatize(word, 'n')


def load_synonyms(synonyms_path=None):
    """Load the CHAIR synonym list; returns (all synonym words, word -> canonical COCO name)."""
    synonyms_path = synonyms_path or paths.COCO_SYNONYMS
    if not os.path.exists(synonyms_path):
        raise FileNotFoundError(
            f"CHAIR synonym list not found at {synonyms_path}; "
            f"run scripts/download.sh --benchmarks")

    with open(synonyms_path) as f:
        synonym_lines = [line.strip().split(', ') for line in f if line.strip()]

    mscoco_objects = []
    inverse_synonym_dict = {}
    for synonym_group in synonym_lines:
        synonym_group = [s.strip() for s in synonym_group if s.strip()]
        mscoco_objects.extend(synonym_group)
        for s in synonym_group:
            inverse_synonym_dict[s] = synonym_group[0]
    return mscoco_objects, inverse_synonym_dict


def build_double_word_dict():
    """Compound terms CHAIR merges before matching (``'wine glas'`` is post-lemmatization)."""
    coco_double_words = [
        'motor bike', 'motor cycle', 'air plane', 'traffic light',
        'street light', 'traffic signal', 'stop light', 'fire hydrant',
        'stop sign', 'parking meter', 'suit case', 'sports ball',
        'baseball bat', 'baseball glove', 'tennis racket', 'wine glass',
        'hot dog', 'cell phone', 'mobile phone', 'teddy bear',
        'hair drier', 'potted plant', 'bow tie', 'laptop computer',
        'stove top oven', 'hot dog', 'teddy bear', 'home plate',
        'train track',
    ]
    animal_words = [
        'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant',
        'bear', 'zebra', 'giraffe', 'animal', 'cub',
    ]
    vehicle_words = ['jet', 'train']

    double_word_dict = {dw: dw for dw in coco_double_words}
    for aw in animal_words:
        double_word_dict['baby %s' % aw] = aw
        double_word_dict['adult %s' % aw] = aw
    for vw in vehicle_words:
        double_word_dict['passenger %s' % vw] = vw
    double_word_dict['bow tie'] = 'tie'
    double_word_dict['toilet seat'] = 'toilet'
    double_word_dict['wine glas'] = 'wine glass'
    return double_word_dict


def load():
    """Return (mscoco_objects, inverse_synonym_dict, double_word_dict)."""
    mscoco_objects, inverse_synonym_dict = load_synonyms()
    return mscoco_objects, inverse_synonym_dict, build_double_word_dict()


def caption_to_words(caption, mscoco_objects, inverse_synonym_dict,
                     double_word_dict):
    """Return (matched synonym words, their canonical COCO names) in caption order, with repeats."""
    nltk = _nltk()
    words = [_singularize(w) for w in nltk.word_tokenize(caption.lower())]

    i = 0
    merged = []
    while i < len(words):
        double_word = ' '.join(words[i:i + 2])
        if double_word in double_word_dict:
            merged.append(double_word_dict[double_word])
            i += 2
        else:
            merged.append(words[i])
            i += 1
    words = merged

    if ('toilet' in words) and ('seat' in words):
        words = [w for w in words if w != 'seat']

    mscoco_set = set(mscoco_objects)
    words = [w for w in words if w in mscoco_set]
    return words, [inverse_synonym_dict[w] for w in words]


def compute_chair(caption, gt_objects, mscoco_objects, inverse_synonym_dict,
                  double_word_dict):
    """Per-caption (mentions, hallucinated mentions, has_hallucination, covered GT objects)."""
    _, node_words = caption_to_words(
        caption, mscoco_objects, inverse_synonym_dict, double_word_dict)
    gt_set = set(gt_objects)
    hallucinated = sum(1 for w in node_words if w not in gt_set)
    return len(node_words), hallucinated, hallucinated > 0, gt_set & set(node_words)


def aggregate(total_coco_words, total_hallucinated_words,
              total_captions, total_captions_with_hal,
              total_gt_objects, total_gt_covered):
    """Return (CHAIR_i, CHAIR_s, coverage) as micro-averaged percentages."""
    chair_i = (total_hallucinated_words / total_coco_words * 100
               if total_coco_words > 0 else 0)
    chair_s = (total_captions_with_hal / total_captions * 100
               if total_captions > 0 else 0)
    coverage = (total_gt_covered / total_gt_objects * 100
                if total_gt_objects > 0 else 0)
    return chair_i, chair_s, coverage


def select_images(coco_image_dir, num_images=NUM_IMAGES, seed=SEED):
    """Seeded sample of val2014 filenames (sorted first, so the sample is machine-independent)."""
    if not os.path.isdir(coco_image_dir):
        raise FileNotFoundError(
            f"COCO val2014 images not found at {coco_image_dir}")
    all_fnames = [f for f in sorted(os.listdir(coco_image_dir))
                  if f.endswith(".jpg")]
    rng = random.Random(seed)
    return rng.sample(all_fnames, min(num_images, len(all_fnames)))


def build_ground_truth(instance_anno_path, caption_anno_path, selected,
                       mscoco_objects, inverse_synonym_dict, double_word_dict,
                       use_caption_augmentation=True):
    """Return (image_id -> GT object names, filename -> image_id), adding caption objects for Object HalBench."""
    if not os.path.exists(instance_anno_path):
        raise FileNotFoundError(
            f"COCO instance annotations not found at {instance_anno_path}")
    with open(instance_anno_path) as f:
        instance_data = json.load(f)

    cat_id_to_name = {cat["id"]: cat["name"]
                      for cat in instance_data["categories"]}
    fname_to_id = {img["file_name"]: img["id"]
                   for img in instance_data["images"]}
    image_objects = {fname_to_id[fn]: set() for fn in selected
                     if fn in fname_to_id}

    for ann in instance_data["annotations"]:
        imid = ann["image_id"]
        if imid in image_objects:
            cat_name = cat_id_to_name.get(ann["category_id"], "")
            if cat_name:
                image_objects[imid].add(
                    inverse_synonym_dict.get(cat_name, cat_name))

    if not use_caption_augmentation:
        return image_objects, fname_to_id

    if not os.path.exists(caption_anno_path):
        raise FileNotFoundError(
            f"COCO caption annotations not found at {caption_anno_path}; "
            f"Object HalBench needs caption-derived ground truth.")
    with open(caption_anno_path) as f:
        caption_data = json.load(f)
    for ann in caption_data["annotations"]:
        imid = ann["image_id"]
        if imid in image_objects:
            _, node_words = caption_to_words(
                ann["caption"], mscoco_objects, inverse_synonym_dict,
                double_word_dict)
            image_objects[imid].update(node_words)
    return image_objects, fname_to_id
