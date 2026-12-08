"""Accuracy experiments.

E5   greedy forward selection of normalization rules + ablation      (DEV only)
E4a  choice of the edit-distance threshold schedule k(m)              (DEV only)
E1   P/R/F1 of every method on TEST.  Every method is run as the real
     algorithm over the concatenation of all 53,038 test spellings.
E4b  sensitivity of the DP methods to k                               (TEST, reported only)
E1b  occurrence-weighted P/R on real text (the 133,724-message corpus)
E1c  precision vs. text size (number of distractor words)
E8   error analysis of the main linear-time and DP methods            (TEST)
"""
import json
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

from common import PROC, RES, SEED, bootstrap_ci, load_groups, macro, prf, queries, write_csv
from romansearch.approx import levenshtein, levenshtein_bounded
from romansearch.exact import kmp_search, rabin_karp_search
from romansearch.normalize import CANDIDATES, PHONETIC, SKELETON, normalize, soundex
from romansearch.search import (EXACT_MATCHERS, Text, sellers_token_distances, whole_word,
                                word_distances)

MIN_GAIN = 0.005      # a rule must raise dev macro-F1 by >= 0.5 points to be kept
KMAX = 3              # largest k stored for the DP methods
N_TEST_QUERIES = 2000  # groups sampled from TEST for E1 (per query protocol)
SCHEDULES = {         # k as a function of the (normalized) query length m
    "k=0": lambda m: 0, "k=1": lambda m: 1, "k=2": lambda m: 2, "k=3": lambda m: 3,
    "scaled(0/1/2)": lambda m: 0 if m <= 3 else 1 if m <= 6 else 2,
    "scaled(1/2)": lambda m: 1 if m <= 6 else 2,
}


_V = {}  # per-worker-process state for multiprocessing


# ----------------------------------------------------------------- DEV (E5, E4a)
class TypeScorer:
    """Fast type-level scoring on a lexicon whose every word is labelled.

    A whole-word method returns the set of distinct words satisfying its match
    criterion, so scoring the criterion on the vocabulary gives exactly what the
    algorithm would return on the concatenated text (E1 runs the algorithms)."""

    def __init__(self, groups, protocol="std"):
        self.groups = groups
        self.vocab = sorted(w for ws in groups.values() for w in ws)
        self.Q = queries(groups, protocol, random.Random(SEED))

    def key_method(self, key):
        buckets = defaultdict(set)
        for w in self.vocab:
            buckets[key(w)].add(w)
        return [prf(buckets[key(q)], set(self.groups[g])) for g, q in self.Q]

    def ed_distances(self, rules=(), workers=7):
        """Per query: (len of normalized query, {word: distance <= KMAX})."""
        with Pool(workers, initializer=_init_dev, initargs=(self.vocab, list(rules))) as pool:
            return pool.map(_dev_query, [q for _, q in self.Q], chunksize=16)

    def ed_scores(self, dists, k_of_m):
        return [prf({w for w, d in dd.items() if d <= k_of_m(m)}, set(self.groups[g]))
                for (g, _), (m, dd) in zip(self.Q, dists)]


def _init_dev(vocab, rules):
    by_len = defaultdict(list)
    for w in vocab:
        nw = normalize(w, rules)
        by_len[len(nw)].append((nw, w))
    _V["by_len"], _V["rules"] = by_len, rules


def _dev_query(q):
    nq = normalize(q, _V["rules"])
    out = {}
    for L in range(len(nq) - KMAX, len(nq) + KMAX + 1):
        for nw, w in _V["by_len"].get(L, ()):
            d = levenshtein_bounded(nq, nw, KMAX)
            if d <= KMAX:
                out[w] = d
    return len(nq), out


def e5(dev):
    sc = TypeScorer(dev)
    score = lambda rules: macro(sc.key_method(lambda w: normalize(w, rules)))  # noqa: E731
    rows, chosen = [], {}
    for preset, pool in (("phonetic", [c for c in CANDIDATES if c != "inner_vowels"]),
                         ("skeleton", list(CANDIDATES))):
        sel, best = [], score([])
        rows.append((preset, 0, "(none: exact)", "", *best))
        step = 0
        while True:
            trials = {c: score(sel + [c]) for c in pool if c not in sel}
            step += 1
            for c, s in trials.items():  # every candidate tried at this step
                rows.append((preset, step, c, "tried", *s))
            if not trials:
                break
            c, s = max(trials.items(), key=lambda x: (x[1][2], x[0]))
            if s[2] - best[2] < MIN_GAIN:
                break
            sel.append(c)
            best = s
            rows.append((preset, step, c, "KEPT", *s))
        chosen[preset] = sel
        print("E5", preset, sel, [round(x, 3) for x in best], flush=True)
    write_csv("e5_ablation.csv", ["preset", "step", "rule", "status", "P", "R", "F1"], rows)
    assert chosen == {"phonetic": PHONETIC, "skeleton": SKELETON}, \
        f"normalize.py presets differ from the dev selection {chosen}"
    # leave-one-out from each final preset
    loo = []
    for preset, sel in chosen.items():
        full = score(sel)
        for c in sel:
            s = score([r for r in sel if r != c])
            loo.append((preset, c, *s, full[2] - s[2]))
    write_csv("e5_leave_one_out.csv", ["preset", "removed_rule", "P", "R", "F1", "F1_drop"], loo)


def e4a(dev):
    sc = TypeScorer(dev)
    rows = []
    for rules_name, rules in (("raw", []), ("phonetic", PHONETIC)):
        dists = sc.ed_distances(rules)
        for name, f in SCHEDULES.items():
            rows.append((rules_name, name, *macro(sc.ed_scores(dists, f))))
            print("E4a", rows[-1], flush=True)
    write_csv("e4a_k_dev.csv", ["words", "schedule", "P", "R", "F1"], rows)
    # For the hybrid M9, k=0 is excluded: it reduces M9 to M5 (phonetic + exact).
    best = {r: max((x for x in rows if x[0] == r and (r == "raw" or x[1] != "k=0")),
                   key=lambda x: x[4])[1] for r in ("raw", "phonetic")}
    (RES / "e4a_choice.json").write_text(json.dumps(best, indent=1))
    return best


# ----------------------------------------------------------------- TEST (E1, E4b, E8)


def _init(tokens):
    _V["raw"] = Text(tokens)
    _V["sdx"] = _V["raw"].derived(soundex)
    _V["pho"] = _V["raw"].derived(lambda w: normalize(w, PHONETIC))
    _V["skl"] = _V["raw"].derived(lambda w: normalize(w, SKELETON))


def _run_query(q):
    """Run every method on the full test text for one query; return retrieved sets
    for the key methods and {token: distance} for the DP methods."""
    raw = _V["raw"]
    exact = {name: whole_word(f, raw, q) for name, f in EXACT_MATCHERS.items()}
    assert len({frozenset(s) for s in exact.values()}) == 1, q  # M1-M3 agree
    pq, sq = normalize(q, PHONETIC), normalize(q, SKELETON)
    pho = whole_word(kmp_search, _V["pho"], pq)
    assert pho == whole_word(rabin_karp_search, _V["pho"], pq), q
    return {
        "exact": exact["M2 KMP"],
        "soundex": whole_word(kmp_search, _V["sdx"], soundex(q)),
        "phonetic": pho,
        "skeleton": whole_word(kmp_search, _V["skl"], sq),
        "word_dp": word_distances(raw.tokens, q, KMAX),
        "sellers": sellers_token_distances(raw, q, KMAX),
        "pho_dp": word_distances(_V["pho"].tokens, pq, KMAX),
        "_m": (len(q), len(pq)),
    }


METHOD_LABELS = {  # method id -> (label, how retrieved set is formed)
    "M1-M3": "Exact (Naive / KMP / Rabin-Karp)",
    "M4": "Soundex + KMP",
    "M5": "Phonetic norm. + KMP",
    "M6": "Skeleton norm. + KMP",
    "M7": "Word-level edit-distance DP",
    "M8": "Sellers approx. substring DP",
    "M9": "Phonetic norm. + edit-distance DP",
}


def retrieved_sets(res, k_raw, k_pho):
    m, pm = res["_m"]
    thr = lambda d, k: {t for t, x in d.items() if x <= k}  # noqa: E731
    return {
        "M1-M3": res["exact"], "M4": res["soundex"], "M5": res["phonetic"], "M6": res["skeleton"],
        "M7": thr(res["word_dp"], SCHEDULES[k_raw](m)),
        "M8": thr(res["sellers"], SCHEDULES[k_raw](m)),
        "M9": thr(res["pho_dp"], SCHEDULES[k_pho](pm)),
    }


def e1(test, choice, workers=7):
    tokens = sorted(w for ws in test.values() for w in ws)
    index = {w: i for i, w in enumerate(tokens)}
    rng = random.Random(SEED)
    sample = sorted(rng.sample(sorted(test), N_TEST_QUERIES))
    sub = {g: test[g] for g in sample}
    per_query, sweep, errors = [], [], []
    with Pool(workers, initializer=_init, initargs=(tokens,)) as pool:
        for protocol in ("std", "var"):
            Q = queries(sub, protocol, random.Random(SEED))
            results = pool.map(_run_query, [q for _, q in Q], chunksize=4)
            for (g, q), res in zip(Q, results):
                rel = {index[w] for w in test[g]}
                for mid, got in retrieved_sets(res, choice["raw"], choice["phonetic"]).items():
                    p, r, f = prf(got, rel)
                    per_query.append((protocol, g, q, mid, len(got), p, r, f))
                    if protocol == "std" and mid in ("M5", "M6", "M7"):
                        errors.append((mid, g, q, sorted(tokens[t] for t in rel - got),
                                       sorted(tokens[t] for t in got - rel)))
                for sched in SCHEDULES:
                    m, pm = res["_m"]
                    for mid, d, mm in (("M7", res["word_dp"], m), ("M8", res["sellers"], m),
                                       ("M9", res["pho_dp"], pm)):
                        k = SCHEDULES[sched](mm)
                        if k <= KMAX:
                            sweep.append((protocol, mid, sched, *prf({t for t, x in d.items() if x <= k}, rel)))
            print("E1 done", protocol, flush=True)
    write_csv("e1_per_query.csv", ["protocol", "group", "query", "method", "n_retrieved", "P", "R", "F1"],
              per_query)
    summary = []
    for protocol in ("std", "var"):
        for mid, label in METHOD_LABELS.items():
            rows = [x[5:] for x in per_query if x[0] == protocol and x[3] == mid]
            p, r, f = macro(rows)
            lo, hi = bootstrap_ci([x[2] for x in rows])
            summary.append((protocol, mid, label, len(rows), p, r, f, lo, hi))
    write_csv("e1_accuracy.csv", ["protocol", "method", "label", "queries", "P", "R", "F1", "F1_lo95", "F1_hi95"],
              summary)
    agg = defaultdict(list)
    for protocol, mid, sched, p, r, f in sweep:
        agg[(protocol, mid, sched)].append((p, r, f))
    write_csv("e4b_k_test.csv", ["protocol", "method", "schedule", "P", "R", "F1"],
              [(*k, *macro(v)) for k, v in sorted(agg.items())])
    return errors


# ----------------------------------------------------------------- E8 error analysis
VOW = set("aeiouy")


def edit_ops(a, b):
    """One optimal alignment of a -> b as a list of (op, char_a, char_b)."""
    n, m = len(a), len(b)
    D = [[i + j if i * j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                ops.append(("sub", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops.append(("del", a[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", b[j - 1]))
            j -= 1
    return ops


def category(a, b):
    """Coarse class of the edits turning a into b (vowels = a e i o u y)."""
    ops = edit_ops(a, b)
    chars = {c for _, x, y in ops for c in (x, y) if c}
    soft = VOW | {"h"}
    if chars <= VOW:
        return "vowels only"
    if chars <= soft:
        return "vowels + h"
    if any(t == "sub" and not {x, y} <= soft for t, x, y in ops):
        return "consonant substituted"
    return "consonant added/dropped"


def e8(errors):
    rows, examples = [], []
    for mid in ("M5", "M6", "M7"):
        miss, fp = Counter(), Counter()
        for m_, g, q, misses, fps in errors:
            if m_ != mid:
                continue
            for w in misses:
                miss[category(q, w)] += 1
            for w in fps:
                fp[category(q, w)] += 1
        for kind, cnt in (("miss", miss), ("false positive", fp)):
            tot = sum(cnt.values())
            for cat, c in cnt.most_common():
                rows.append((mid, kind, cat, c, c / tot if tot else 0))
    write_csv("e8_error_categories.csv", ["method", "error", "category", "count", "share"], rows)
    rng = random.Random(SEED)
    for mid in ("M5", "M6", "M7"):
        ms = [(q, w) for m_, g, q, misses, _ in errors if m_ == mid for w in misses]
        fs = [(q, w) for m_, g, q, _, fps in errors if m_ == mid for w in fps]
        for kind, pool in (("miss", ms), ("false positive", fs)):
            for q, w in rng.sample(pool, min(20, len(pool))):
                examples.append((mid, kind, q, w, levenshtein(q, w), category(q, w)))
    write_csv("e8_error_examples.csv", ["method", "error", "query", "word", "edit_distance", "category"],
              examples)


# ----------------------------------------------------------------- E1b real corpus
def e1b(test, dev, choice, n_queries=N_TEST_QUERIES):
    """Occurrence-weighted evaluation on the real corpus.  A corpus word is judged
    relevant if it is in the query's gold group, wrong if it is in another gold
    group (dev or test), and unjudged if the gold lexicon does not contain it.
    Whole-word methods are decided per word type, so each type is scored once
    and weighted by its corpus frequency.  Sellers (M8) is not run here."""
    counts = Counter((PROC / "corpus_clean.txt").read_text().split())
    owner = {w: g for G in (dev, test) for g, ws in G.items() for w in ws}
    present = sorted(g for g, ws in test.items() if any(counts[w] for w in ws))
    sample = sorted(random.Random(SEED).sample(present, min(n_queries, len(present))))
    vocab = sorted(counts)
    keys = {"M4": soundex, "M5": lambda w: normalize(w, PHONETIC), "M6": lambda w: normalize(w, SKELETON)}
    buckets = {mid: defaultdict(set) for mid in keys}
    by_len, pho_by_len = defaultdict(list), defaultdict(list)
    for w in vocab:
        for mid, f in keys.items():
            buckets[mid][f(w)].add(w)
        by_len[len(w)].append(w)
        pw = normalize(w, PHONETIC)
        pho_by_len[len(pw)].append((pw, w))
    rows = []
    for g in sample:
        q = g
        got = {"M1-M3": {q} if counts[q] else set()}
        for mid, f in keys.items():
            got[mid] = buckets[mid][f(q)]
        k = SCHEDULES[choice["raw"]](len(q))
        got["M7"] = {w for L in range(len(q) - k, len(q) + k + 1) for w in by_len.get(L, ())
                     if levenshtein_bounded(q, w, k) <= k}
        pq = normalize(q, PHONETIC)
        k = SCHEDULES[choice["phonetic"]](len(pq))
        got["M9"] = {w for L in range(len(pq) - k, len(pq) + k + 1) for pw, w in pho_by_len.get(L, ())
                     if levenshtein_bounded(pq, pw, k) <= k}
        rel_occ = sum(counts[w] for w in test[g])
        for mid, ws in got.items():
            tp = sum(counts[w] for w in ws if owner.get(w) == g)
            fp = sum(counts[w] for w in ws if w in owner and owner[w] != g)
            unj = sum(counts[w] for w in ws if w not in owner)
            rows.append((g, mid, rel_occ, tp, fp, unj, len(ws)))
    write_csv("e1b_corpus_per_query.csv", ["group", "method", "relevant_occ", "tp_occ", "fp_occ",
                                           "unjudged_occ", "types_retrieved"], rows)
    summary = []
    for mid in ("M1-M3", "M4", "M5", "M6", "M7", "M9"):
        r = [x for x in rows if x[1] == mid]
        tp, fp, unj, rel = (sum(x[i] for x in r) for i in (3, 4, 5, 2))
        macro_r = sum(x[3] / x[2] for x in r) / len(r)
        summary.append((mid, METHOD_LABELS[mid], len(r), rel, tp / rel, macro_r,
                        tp / (tp + fp) if tp + fp else 0, unj / (tp + fp + unj) if tp + fp + unj else 0))
    write_csv("e1b_corpus_accuracy.csv", ["method", "label", "queries", "relevant_occ", "recall_micro",
                                          "recall_macro", "precision_judged_micro", "unjudged_share"], summary)


def e1c(test, choice, fractions=(0.0, 0.25, 0.5, 1.0)):
    """Precision vs. text size: the E1 query groups (std queries) are always in the
    text; a growing random share of the other test groups is added as distractors.
    Whole-word criteria are scored per word (same output as the algorithms, E1)."""
    rng = random.Random(SEED)
    sample = sorted(rng.sample(sorted(test), N_TEST_QUERIES))
    others = sorted(set(test) - set(sample))
    random.Random(SEED).shuffle(others)
    keys = {"M1-M3": lambda w: w, "M4": soundex, "M5": lambda w: normalize(w, PHONETIC),
            "M6": lambda w: normalize(w, SKELETON)}
    rows = []
    for frac in fractions:
        groups = {g: test[g] for g in sample + others[:int(frac * len(others))]}
        vocab = [w for ws in groups.values() for w in ws]
        buckets = {mid: defaultdict(set) for mid in keys}
        by_len = defaultdict(list)
        for w in vocab:
            for mid, f in keys.items():
                buckets[mid][f(w)].add(w)
            by_len[len(w)].append(w)
        res = defaultdict(list)
        for g in sample:
            rel = set(test[g])
            for mid, f in keys.items():
                res[mid].append(prf(buckets[mid][f(g)], rel))
            k = SCHEDULES[choice["raw"]](len(g))
            got = {w for L in range(len(g) - k, len(g) + k + 1) for w in by_len.get(L, ())
                   if levenshtein_bounded(g, w, k) <= k}
            res["M7"].append(prf(got, rel))
        for mid, v in res.items():
            rows.append((frac, len(groups), len(vocab), mid, *macro(v)))
        print("E1c", frac, len(vocab), flush=True)
    write_csv("e1c_text_size.csv", ["distractor_fraction", "groups", "spellings", "method", "P", "R", "F1"], rows)


if __name__ == "__main__":
    dev, test = load_groups("dev"), load_groups("test")
    todo = sys.argv[1:] or ["e5", "e4a", "e1", "e1b", "e1c"]
    if "e5" in todo:
        e5(dev)
    choice = e4a(dev) if "e4a" in todo else json.loads((RES / "e4a_choice.json").read_text())
    if "e1" in todo:
        e8(e1(test, choice))
    if "e1b" in todo:
        e1b(test, dev, choice)
    if "e1c" in todo:
        e1c(test, choice)
