"""Download raw data from the original sources and build data/processed/.

    python scripts/get_data.py

Raw files are not redistributed in this repository (the gold lexicon has no
licence attached); this script fetches them from their authors' locations.
"""
import hashlib
import json
import random
import re
import subprocess
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
SEED = 42
DEV_FRACTION = 0.30

SOURCES = {
    # Khan & Karim (2012) gold standard, as released with Khan et al. (2022), NLE 28:93-123
    "khan_gold_standard_urdu.txt":
        "https://raw.githubusercontent.com/abdulrafae/normalization/master/"
        "Experiments%20%26%20Evaluation/Input%20Files/Gold%20Standard_urdu.txt",
    # M. K. Ahmad, RomanUrdu-NLP-Sentiment-Corpus (Apache-2.0)
    "inferencelab_corpus.csv":
        "https://huggingface.co/datasets/Inferencelab/RomanUrdu-NLP-Sentiment-Corpus/"
        "resolve/main/RomanUrdu_NLP_Sentiment-Corpus.csv",
    # English control text for E7: Pride and Prejudice, Project Gutenberg eBook #1342
    "gutenberg_1342.txt": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
}


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = RAW / name
        if not path.exists():
            print("downloading", name)
            try:
                urllib.request.urlretrieve(url, path)
            except OSError:  # e.g. Python without a CA bundle: use the system curl
                subprocess.run(["curl", "-fsSL", "-o", str(path), url], check=True)
    sums = {n: hashlib.sha256((RAW / n).read_bytes()).hexdigest() for n in SOURCES}
    (RAW / "SHA256SUMS.json").write_text(json.dumps(sums, indent=1))


def build_groups():
    """Group = standard form + every variant mapped to it. Entries containing
    characters outside a-z (the release masks some letters with '_') are dropped."""
    groups = defaultdict(set)
    dropped = 0
    for line in open(RAW / "khan_gold_standard_urdu.txt", encoding="utf-8"):
        var, std = line.rstrip("\n").split(",")
        if re.fullmatch("[a-z]+", var) and re.fullmatch("[a-z]+", std):
            groups[std].update((var, std))
        else:
            dropped += 1
    groups = {s: sorted(v) for s, v in groups.items() if len(v) >= 2}
    owner = {}
    for s, vs in groups.items():
        for v in vs:
            assert owner.setdefault(v, s) == s, f"{v} in two groups"
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    cut = int(len(keys) * DEV_FRACTION)
    split = {"dev": {k: groups[k] for k in sorted(keys[:cut])},
             "test": {k: groups[k] for k in sorted(keys[cut:])}}
    for name, g in split.items():
        (OUT / f"groups_{name}.json").write_text(json.dumps(g, indent=0))
    return dropped, split


def clean_corpus():
    import csv
    csv.field_size_limit(sys.maxsize)
    lines, rows = [], 0
    with open(RAW / "inferencelab_corpus.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows += 1
            msg = " ".join(re.sub("[^a-z0-9]+", " ", row["message"].lower()).split())
            if msg:
                lines.append(msg)
    (OUT / "corpus_clean.txt").write_text("\n".join(lines) + "\n")
    return lines, rows


def clean_english():
    raw = (RAW / "gutenberg_1342.txt").read_text(encoding="utf-8")
    body = raw.split("*** START OF")[1].split("*** END OF")[0]  # drop licence header/footer
    text = " ".join(re.sub("[^a-z0-9]+", " ", body.lower()).split())
    (OUT / "english_clean.txt").write_text(text + "\n")
    return text


if __name__ == "__main__":
    download()
    OUT.mkdir(parents=True, exist_ok=True)
    dropped, split = build_groups()
    lines, rows = clean_corpus()
    eng = clean_english()
    stats = {
        "gold_entries_dropped_nonalpha": dropped,
        **{f"{k}_groups": len(v) for k, v in split.items()},
        **{f"{k}_spellings": sum(map(len, v.values())) for k, v in split.items()},
        "corpus_rows": rows,
        "corpus_messages": len(lines),
        "corpus_chars": sum(map(len, lines)) + len(lines),
        "english_chars": len(eng),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
