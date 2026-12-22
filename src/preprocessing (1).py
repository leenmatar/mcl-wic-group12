# Data loading and preprocessing for MCL-WiC (SemEval-2021 Task 2) - Group 12
# The baseline and XLM-RoBERTa notebooks both use prepare_data() from this file.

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
URL = "https://zenodo.org/records/5144515/files/MCL-WiC.zip?download=1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
OUT_DIR = os.path.join(ROOT, "data", "processed")

FILES = ["training.en-en", "dev.en-en", "dev.ar-ar", "test.en-en", "test.ar-ar", "test.en-ar"]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


def download():
    # download the official zip and unzip it (it has more zip files inside)
    if glob.glob(RAW_DIR + "/**/*.data", recursive=True):
        return
    os.makedirs(RAW_DIR, exist_ok=True)
    zip_path = os.path.join(RAW_DIR, "MCL-WiC.zip")
    urllib.request.urlretrieve(URL, zip_path)
    zipfile.ZipFile(zip_path).extractall(RAW_DIR)
    for z in glob.glob(RAW_DIR + "/**/*.zip", recursive=True):
        if z != zip_path:
            zipfile.ZipFile(z).extractall(z[:-4])


def find(filename):
    return sorted(glob.glob(RAW_DIR + "/**/" + filename, recursive=True))[0]


def read_ranges(r):
    # the English-Arabic test file writes positions as "116-122" instead of start/end
    parts = re.findall(r"(\d+)-(\d+)", r)
    return int(parts[0][0]), int(parts[-1][1])


def load(name):
    data = json.load(open(find(name + ".data"), encoding="utf-8"))
    gold = json.load(open(find(name + ".gold"), encoding="utf-8"))
    df = pd.DataFrame(data)
    labels = {g["id"]: g["tag"] for g in gold}
    df["label"] = df["id"].map(labels).map({"T": 1, "F": 0})
    for k in ["1", "2"]:
        if "ranges" + k in df.columns:
            df["start" + k] = [read_ranges(r)[0] for r in df["ranges" + k]]
            df["end" + k] = [read_ranges(r)[1] for r in df["ranges" + k]]
        df["start" + k] = df["start" + k].astype(int)
        df["end" + k] = df["end" + k].astype(int)
    df["split"], df["pair"] = name.split(".")
    return df


def load_all():
    download()
    return {name: load(name) for name in FILES}


def is_arabic(text):
    return re.search(r"[\u0600-\u06FF]", text) is not None


def normalize_arabic(text):
    text = unicodedata.normalize("NFKC", text)          # joined letters like ﻻ -> لا
    text = re.sub("[أإآٱ]", "ا", text)                   # one form of alef
    text = text.replace("ـ", "")                         # tatweel
    text = re.sub(r"[\u064B-\u0652\u0670]", "", text)    # diacritics
    return text


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def mark(sentence, start, end):
    # we add the markers first, while the positions are still correct
    return sentence[:start] + "<t> " + sentence[start:end] + " </t>" + sentence[end:]


def process_sentence(sentence, start, end):
    text = clean(mark(sentence, start, end))
    if is_arabic(sentence):
        text = normalize_arabic(text)
    return text


def preprocess(df):
    df = df.copy()
    df["s1_marked"] = [process_sentence(s, a, b) for s, a, b in zip(df.sentence1, df.start1, df.end1)]
    df["s2_marked"] = [process_sentence(s, a, b) for s, a, b in zip(df.sentence2, df.start2, df.end2)]
    df["lemma_clean"] = [normalize_arabic(l) if is_arabic(l) else l for l in df.lemma]
    return df


def swap_sentences(df):
    # each training pair is added again with the two sentences swapped (same label)
    swapped = df.copy()
    swapped["id"] = df["id"] + "_swap"
    for a, b in [("sentence1", "sentence2"), ("start1", "start2"), ("end1", "end2"), ("s1_marked", "s2_marked")]:
        swapped[a], swapped[b] = df[b].values, df[a].values
    return pd.concat([df, swapped], ignore_index=True)


def prepare_data(augment=True):
    # augment=False keeps the training set without swapping (for the ablation study)
    set_seed()
    os.makedirs(OUT_DIR, exist_ok=True)
    data = {}
    for name, df in load_all().items():
        df = preprocess(df)
        file = name + ".csv"
        if name.startswith("training"):
            if augment:
                df = swap_sentences(df)
            else:
                file = name + ".noswap.csv"
        df.to_csv(os.path.join(OUT_DIR, file), index=False)
        data[name] = df
    return data
