"""
Data loading and preprocessing for MCL-WiC (SemEval-2021 Task 2).
Group 12 - NLP (03007401), Phase II.

Used by all three notebooks, so the baseline and XLM-RoBERTa get exactly
the same input.

Main entry point:
    from src.preprocessing import prepare_data
    data = prepare_data()            # dict: name -> processed DataFrame
    train = data["training.en-en"]   # 16,000 rows after sentence swapping

Steps (same order as the Phase I report, Section 4):
    1. Put markers around the target word, using the given character positions.
    2. Light cleaning: control characters and extra spaces.
    3. Arabic only: unify alef forms, remove tatweel, remove diacritics.
       The Arabic target lemma also loses its diacritics.
    4. Training set only: add a copy of each pair with the two sentences swapped.
"""

import glob
import json
import os
import random
import re
import unicodedata
import urllib.request
import zipfile

import numpy as np
import pandas as pd

SEED = 42

# Official data: Martelli et al. (2021), Zenodo, CC BY 4.0
ZENODO_URL = "https://zenodo.org/records/5144515/files/MCL-WiC.zip?download=1"

# The six files we use: (split, language pair)
SPLITS = [
    ("training", "en-en"),
    ("dev", "en-en"),
    ("dev", "ar-ar"),
    ("test", "en-en"),
    ("test", "ar-ar"),
    ("test", "en-ar"),
]

OPEN_MARK, CLOSE_MARK = "<t>", "</t>"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")


def set_seed(seed=SEED):
    """Fix the random seed so every run gives the same result."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- download

def download_mclwic(raw_dir=RAW_DIR):
    """Download the official zip from Zenodo and unzip it (also the inner zips)."""
    os.makedirs(raw_dir, exist_ok=True)
    if glob.glob(os.path.join(raw_dir, "**", "*.data"), recursive=True):
        return raw_dir  # already there
    zip_path = os.path.join(raw_dir, "MCL-WiC.zip")
    if not os.path.exists(zip_path):
        print("Downloading MCL-WiC from Zenodo ...")
        urllib.request.urlretrieve(ZENODO_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw_dir)
    for inner in glob.glob(os.path.join(raw_dir, "**", "*.zip"), recursive=True):
        if os.path.abspath(inner) != os.path.abspath(zip_path):
            with zipfile.ZipFile(inner) as z:
                z.extractall(inner[:-4])
    return raw_dir


def _find(raw_dir, filename):
    hits = sorted(glob.glob(os.path.join(raw_dir, "**", filename), recursive=True))
    if not hits:
        raise FileNotFoundError(f"{filename} not found under {raw_dir}")
    return hits[0]


# ---------------------------------------------------------------- loading

def _parse_ranges(value):
    """The English-Arabic test file gives positions as 'ranges' ("116-122"),
    not start/end. A range list such as "68-75,80-85" is read as one span
    from the first start to the last end."""
    spans = [tuple(int(x) for x in part.split("-"))
             for part in re.split(r"[,;\s]+", str(value)) if "-" in part]
    return min(a for a, _ in spans), max(b for _, b in spans)


def load_split(split, pair, raw_dir=RAW_DIR):
    """One official file + its gold labels -> DataFrame (label: 1 = True, 0 = False)."""
    name = f"{split}.{pair}"
    with open(_find(raw_dir, name + ".data"), encoding="utf-8") as f:
        data = json.load(f)
    with open(_find(raw_dir, name + ".gold"), encoding="utf-8") as f:
        gold = {g["id"]: g["tag"] for g in json.load(f)}
    df = pd.DataFrame(data)
    for k in ("1", "2"):
        if f"start{k}" not in df.columns and f"ranges{k}" in df.columns:
            spans = df[f"ranges{k}"].map(_parse_ranges)
            df[f"start{k}"] = [a for a, _ in spans]
            df[f"end{k}"] = [b for _, b in spans]
    for col in ["start1", "end1", "start2", "end2"]:
        df[col] = df[col].astype(int)
    df["label"] = df["id"].map(gold).map({"T": 1, "F": 0})
    df["split"], df["pair"] = split, pair
    return df


def load_all(raw_dir=RAW_DIR):
    """All six files we use, as a dict name -> DataFrame."""
    return {f"{s}.{p}": load_split(s, p, raw_dir) for s, p in SPLITS}


# ---------------------------------------------------------------- cleaning

ARABIC_CHARS = re.compile(r"[\u0600-\u06FF]")
ALEF_FORMS = re.compile(r"[\u0622\u0623\u0625\u0671]")        # آ أ إ ٱ -> ا
TATWEEL = "\u0640"                                              # ـ
DIACRITICS = re.compile(r"[\u064B-\u0652\u0670]")               # tashkeel + dagger alef
CONTROL = re.compile(r"[\u0000-\u0008\u000B-\u001F\u007F\u200B-\u200F\u202A-\u202E\u2066-\u2069]")


def is_arabic(text):
    return bool(ARABIC_CHARS.search(str(text)))


def normalize_arabic(text):
    """Unify alef forms, remove tatweel and diacritics.
    NFKC first turns presentation forms (for example the joined lam-alef ﻻ,
    which appears in the test files) back into normal letters."""
    text = unicodedata.normalize("NFKC", text)
    text = ALEF_FORMS.sub("\u0627", text)
    text = text.replace(TATWEEL, "")
    return DIACRITICS.sub("", text)


def clean_text(text):
    """Light cleaning only: control characters and extra spaces."""
    text = unicodedata.normalize("NFC", text)
    text = CONTROL.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def mark_target(sentence, start, end):
    """Put <t> ... </t> around the target word, using its character positions.
    This is done BEFORE cleaning, so the positions are still correct."""
    return f"{sentence[:start]}{OPEN_MARK} {sentence[start:end]} {CLOSE_MARK}{sentence[end:]}"


def preprocess_sentence(sentence, start, end):
    """Markers -> cleaning -> Arabic normalisation (Arabic sentences only)."""
    text = clean_text(mark_target(sentence, start, end))
    return normalize_arabic(text) if is_arabic(sentence) else text


def preprocess_df(df):
    """Add the processed columns to one split."""
    out = df.copy()
    out["target1"] = [s[a:b] for s, a, b in zip(df.sentence1, df.start1, df.end1)]
    out["target2"] = [s[a:b] for s, a, b in zip(df.sentence2, df.start2, df.end2)]
    out["s1_marked"] = [preprocess_sentence(s, a, b) for s, a, b in zip(df.sentence1, df.start1, df.end1)]
    out["s2_marked"] = [preprocess_sentence(s, a, b) for s, a, b in zip(df.sentence2, df.start2, df.end2)]
    out["lemma_clean"] = [normalize_arabic(l) if is_arabic(l) else l for l in df.lemma]
    out["augmented"] = False
    return out


def augment_swap(df):
    """Training only: add a copy of every pair with the two sentences swapped (same label)."""
    swap = df.copy()
    swap["id"] = swap["id"] + "_swap"
    pairs = [("sentence1", "sentence2"), ("start1", "start2"), ("end1", "end2"),
             ("target1", "target2"), ("s1_marked", "s2_marked")]
    for a, b in pairs:
        swap[[a, b]] = df[[b, a]].values
    swap["augmented"] = True
    return pd.concat([df, swap], ignore_index=True)


# ---------------------------------------------------------------- checks

def check_positions(df):
    """Rows where a position is out of range or points at an empty string."""
    bad = []
    for _, r in df.iterrows():
        for s, a, b in [(r.sentence1, r.start1, r.end1), (r.sentence2, r.start2, r.end2)]:
            if not (0 <= a < b <= len(s)) or not s[a:b].strip():
                bad.append(r.id)
                break
    return bad


def shared_lemmas(train, other):
    return sorted(set(train.lemma) & set(other.lemma))


def leaked_pairs(train, other):
    """Sentence pairs that appear in both sets (in either order)."""
    seen = set(zip(train.sentence1, train.sentence2)) | set(zip(train.sentence2, train.sentence1))
    return [i for i, a, b in zip(other.id, other.sentence1, other.sentence2) if (a, b) in seen]


# ---------------------------------------------------------------- pipeline

COLUMNS = ["id", "split", "pair", "lemma", "lemma_clean", "pos", "sentence1", "sentence2",
           "start1", "end1", "start2", "end2", "target1", "target2",
           "s1_marked", "s2_marked", "label", "augmented"]


def prepare_data(raw_dir=RAW_DIR, out_dir=PROCESSED_DIR, augment=True, force=False):
    """Download (if needed), preprocess and save all splits. Returns name -> DataFrame.
    augment=False gives the training set without sentence swapping (for the ablation)."""
    set_seed()
    suffix = "" if augment else ".noswap"
    names = [f"{s}.{p}" for s, p in SPLITS]
    paths = {n: os.path.join(out_dir, n + (suffix if n.startswith("training") else "") + ".csv") for n in names}
    if not force and all(os.path.exists(p) for p in paths.values()):
        return {n: pd.read_csv(p, keep_default_na=False) for n, p in paths.items()}

    download_mclwic(raw_dir)
    os.makedirs(out_dir, exist_ok=True)
    data = {}
    for name, df in load_all(raw_dir).items():
        df = preprocess_df(df)
        if name.startswith("training") and augment:
            df = augment_swap(df)
        df = df[COLUMNS]
        df.to_csv(paths[name], index=False, encoding="utf-8")
        data[name] = df
    return data
