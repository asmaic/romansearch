"""Runtime experiments.

E2  runtime vs text length n (corpus prefixes), fixed pattern
E3  runtime vs pattern length m on natural text, plus adversarial inputs
E3b Rabin-Karp's verification cost on T = a^n, P = a^m for large m
E6  per-query time of every method on the test lexicon text (x-axis of the Pareto plot)
E7  Rabin-Karp spurious hits on Roman Urdu vs English for several moduli q

Every timing is the median of REPS runs on one machine (see results/machine.json).
Preprocessing that a search engine would do once per text (tokenising,
normalising the text) is timed separately from the per-query search.
"""
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from collections import Counter

from accuracy import SCHEDULES
from common import PROC, RES, SEED, load_groups, write_csv
from romansearch.approx import sellers_search, word_dp_search
from romansearch.exact import kmp_search, naive_search, rabin_karp_search
from romansearch.normalize import SKELETON, normalize, normalize_text, soundex

REPS = 5
PATTERN = "zindagi"


def median_time(f, reps=REPS):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def search_methods(text, tokens, ntext, ktext, stext, ntokens, P):
    """name -> zero-arg callable doing one query against prepared text views."""
    choice = json.loads((RES / "e4a_choice.json").read_text())  # k chosen on dev (E4a)
    k, nP = SCHEDULES[choice["raw"]](len(P)), normalize(P)
    nk = SCHEDULES[choice["phonetic"]](len(nP))
    return {
        "Naive": lambda: naive_search(text, P),
        "KMP": lambda: kmp_search(text, P),
        "Rabin-Karp": lambda: rabin_karp_search(text, P),
        "Soundex+KMP": lambda: kmp_search(stext, soundex(P)),
        "Phonetic+KMP": lambda: kmp_search(ntext, nP),
        "Phonetic+Rabin-Karp": lambda: rabin_karp_search(ntext, nP),
        "Skeleton+KMP": lambda: kmp_search(ktext, normalize(P, SKELETON)),
        "Word DP": lambda: word_dp_search(tokens, P, k),
        "Word DP+LF": lambda: word_dp_search(tokens, P, k, length_filter=True),
        "Norm+Word DP": lambda: word_dp_search(ntokens, nP, nk),
        "Sellers": lambda: sellers_search(text, P, k),
    }


def prepare(text):
    tokens = text.split()
    return dict(tokens=tokens, ntext=normalize_text(text), ktext=normalize_text(text, SKELETON),
                stext=" ".join(soundex(w) for w in tokens),
                ntokens=[normalize(w) for w in tokens])


def e2():
    lines = (PROC / "corpus_clean.txt").read_text().split("\n")[:-1]
    sizes = [1000, 5000, 10000, 25000, 50000, 100000, len(lines)]
    rows = []
    for s in sizes:
        text = " ".join(lines[:s])
        prep_t = {"Tokenise": median_time(lambda: text.split()),
                  "Normalise text": median_time(lambda: normalize_text(text))}
        v = prepare(text)
        for name, f in {**search_methods(text, **v, P=PATTERN)}.items():
            rows.append((s, len(text), name, median_time(f)))
            print("E2", s, len(text), name, round(rows[-1][-1], 4), flush=True)
        rows += [(s, len(text), n, t) for n, t in prep_t.items()]
    write_csv("e2_runtime_vs_n.csv", ["messages", "n_chars", "method", "seconds"], rows)


def e3():
    lines = (PROC / "corpus_clean.txt").read_text().split("\n")[:-1]
    text = " ".join(lines[:25000])
    v = prepare(text)
    freq = Counter(v["tokens"])
    rows = []
    for m in range(3, 16):
        P = max((w for w in freq if len(w) == m), key=lambda w: (freq[w], w))
        for name, f in search_methods(text, **v, P=P).items():
            rows.append(("natural", m, P, len(text), name, median_time(f)))
        print("E3", m, P, flush=True)
    # Adversarial inputs (n = 200,000): text a^n.
    #   P = a^(m-1)b : Naive does ~m comparisons per shift; KMP stays linear.
    #   P = a^m      : every window matches, so Rabin-Karp verifies each one (Theta(nm)).
    n = 200_000
    T = "a" * n
    for m in range(3, 16):
        for case, P in (("a^(m-1)b", "a" * (m - 1) + "b"), ("a^m", "a" * m)):
            for name, f in (("Naive", naive_search), ("KMP", kmp_search), ("Rabin-Karp", rabin_karp_search)):
                rows.append((case, m, P, n, name, median_time(lambda: f(T, P), reps=3)))
        print("E3 adversarial", m, flush=True)
    write_csv("e3_runtime_vs_m.csv", ["input", "m", "pattern", "n_chars", "method", "seconds"], rows)


def e3b():
    """Rabin-Karp verifies a hash hit with one slice comparison, which CPython runs
    in C; its Theta(m) cost per window only shows for large m. T = a^n, P = a^m:
    every window is a valid match, so every window is verified."""
    n = 200_000
    T = "a" * n
    rows = []
    for m in (16, 64, 256, 1024, 4096, 16384):
        P = "a" * m
        for name, f in (("KMP", kmp_search), ("Rabin-Karp", rabin_karp_search)):
            rows.append((m, n, name, median_time(lambda: f(T, P), reps=3)))
        print("E3b", m, flush=True)
    write_csv("e3b_large_m.csv", ["m", "n_chars", "method", "seconds"], rows)


def e6(n_queries=20):
    test = load_groups("test")
    tokens = sorted(w for ws in test.values() for w in ws)
    text = " ".join(tokens)
    v = prepare(text)
    qs = random.Random(SEED).sample(sorted(test), n_queries)
    rows = []
    for q in qs:
        for name, f in search_methods(text, **v, P=q).items():
            rows.append((q, name, median_time(f)))
        print("E6", q, flush=True)
    write_csv("e6_query_time.csv", ["query", "method", "seconds"], rows)
    t = median_time(lambda: normalize_text(text))
    write_csv("e6_preprocessing.csv", ["step", "seconds", "n_chars"],
              [("normalise lexicon text", t, len(text))])


def e7():
    ru = (PROC / "corpus_clean.txt").read_text().replace("\n", " ")
    en = (PROC / "english_clean.txt").read_text().strip()
    n = min(len(ru), len(en))
    texts = {"Roman Urdu": ru[:n], "English": en[:n]}
    rows = []
    for lang, T in texts.items():
        freq = Counter(T.split())
        pats = [w for w, _ in freq.most_common() if 5 <= len(w) <= 7][:20]
        for q in (11, 101, 1009, 10007, 1_000_000_007):
            spurious = windows = 0
            for P in pats:
                st = {}
                rabin_karp_search(T, P, q=q, stats=st)
                spurious += st["spurious"]
                windows += st["windows"]
            rows.append((lang, n, q, len(pats), windows, spurious, windows / q))
            print("E7", lang, q, spurious, round(windows / q), flush=True)
    write_csv("e7_spurious_hits.csv",
              ["language", "n_chars", "q", "patterns", "windows", "spurious", "expected_if_uniform"], rows)


def machine():
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor()}
    try:
        info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                     capture_output=True, text=True).stdout.strip()
        info["ram_bytes"] = int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                               capture_output=True, text=True).stdout)
    except (OSError, ValueError):
        pass
    (RES / "machine.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    machine()
    todo = sys.argv[1:] or ["e7", "e3", "e3b", "e6", "e2"]
    for name in todo:
        globals()[name]()
