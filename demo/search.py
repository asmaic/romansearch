"""Search the Roman Urdu corpus for a word and its spelling variants.

    python demo/search.py zindagi
    python demo/search.py zindagi --method skeleton
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from romansearch.approx import levenshtein  # noqa: E402
from romansearch.normalize import PHONETIC, SKELETON, normalize, soundex  # noqa: E402

METHODS = {
    "exact": lambda q, w: w == q,
    "soundex": lambda q, w: soundex(w) == soundex(q),
    "phonetic": lambda q, w: normalize(w, PHONETIC) == normalize(q, PHONETIC),
    "skeleton": lambda q, w: normalize(w, SKELETON) == normalize(q, SKELETON),
    "editdist": lambda q, w: abs(len(w) - len(q)) <= 1 and levenshtein(q, w) <= 1,  # k=1 chosen on dev
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--method", choices=METHODS, default="phonetic")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    corpus = ROOT / "data" / "processed" / "corpus_clean.txt"
    counts = Counter(corpus.read_text().split())
    q = a.query.lower()
    hits = Counter({w: c for w, c in counts.items() if METHODS[a.method](q, w)})
    print(f"{a.method}: {len(hits)} spellings, {sum(hits.values())} occurrences "
          f"(exact '{q}': {counts[q]} occurrences)")
    for w, c in hits.most_common(a.top):
        print(f"  {c:7d}  {w}")
