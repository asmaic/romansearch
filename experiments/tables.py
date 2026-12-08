"""LaTeX tables and number macros for the paper, generated from results/*.csv so
that no reported number is typed by hand.  Output: paper/generated/."""
import csv
import json
import statistics
from collections import Counter, defaultdict

from common import PROC, RES, ROOT, load_groups

OUT = ROOT / "paper" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
MACROS = {}


def read(name):
    with open(RES / name) as f:
        return list(csv.DictReader(f))


def num(x, d=3):
    return f"{float(x):.{d}f}"


DIGITS = "Zero One Two Three Four Five Six Seven Eight Nine".split()


def macro(name, value):
    """LaTeX macro names cannot contain digits: M5F1 -> MFiveFOne."""
    name = "".join(DIGITS[int(c)] if c.isdigit() else c for c in name)
    assert name.isalpha(), name
    MACROS[name] = value


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


def intc(x):
    return f"{int(x):,}".replace(",", "{,}")


# ---------------------------------------------------------------- data statistics
def data_stats():
    st = json.loads((PROC / "stats.json").read_text())
    dev, test = load_groups("dev"), load_groups("test")
    counts = Counter((PROC / "corpus_clean.txt").read_text().split())
    gold = {w for G in (dev, test) for ws in G.values() for w in ws}
    tok = sum(counts.values())
    cov = sum(c for w, c in counts.items() if w in gold)
    rows = []
    for name, G in (("Dev", dev), ("Test", test)):
        sizes = [len(v) for v in G.values()]
        lens = [len(w) for v in G.values() for w in v]
        rows.append(f"{name} groups & {intc(len(G))} & {intc(sum(sizes))} & "
                    f"{statistics.mean(sizes):.2f} & {max(sizes)} & {statistics.mean(lens):.2f} \\\\")
    write("tab_data.tex", [
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"Split & Groups & Spellings & Mean size & Max size & Mean length \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"])
    macro("NDropped", intc(st["gold_entries_dropped_nonalpha"]))
    raw = ROOT / "data" / "raw" / "khan_gold_standard_urdu.txt"
    macro("NGoldPairs", intc(sum(1 for _ in open(raw, encoding="utf-8"))))
    macro("NGroups", intc(st["dev_groups"] + st["test_groups"]))
    macro("NDevGroups", intc(st["dev_groups"]))
    macro("NTestGroups", intc(st["test_groups"]))
    macro("NDevSpell", intc(st["dev_spellings"]))
    macro("NTestSpell", intc(st["test_spellings"]))
    macro("CorpusRows", intc(st["corpus_rows"]))
    macro("CorpusMsgs", intc(st["corpus_messages"]))
    macro("CorpusChars", intc(st["corpus_chars"]))
    macro("CorpusTokens", intc(tok))
    macro("CorpusTypes", intc(len(counts)))
    macro("CorpusGoldCoverage", f"{100 * cov / tok:.1f}")
    macro("EnglishChars", intc(st["english_chars"]))
    macro("TestText", intc(sum(len(w) + 1 for v in test.values() for w in v) - 1))
    z = sorted(test.get("zindagi") or dev.get("zindagi"))
    macro("ZindagiSpellings", str(len(z)))


# ---------------------------------------------------------------- E5 ablation (dev)
RULE_TEX = {
    "squeeze": r"collapse letter runs (\word{nahiii}$\to$\word{nahi})",
    "final_vowel": r"word-final \texttt{ay/ae/ai/ey/ei}$\to$\texttt{e}, \texttt{y/ee}$\to$\texttt{i}",
    "e_i": r"\texttt{e}$\to$\texttt{i}",
    "u_o": r"\texttt{o}$\to$\texttt{u}",
    "long_vowels": r"\texttt{ee/ii}$\to$\texttt{i}, \texttt{oo/uu}$\to$\texttt{u}, \texttt{aa}$\to$\texttt{a}",
    "z_s": r"\texttt{z/x}$\to$\texttt{s}",
    "inner_vowels": r"delete vowels after the first letter",
    "q_k": r"\texttt{q/ck/c}$\to$\texttt{k}",
    "v_w": r"\texttt{v}$\to$\texttt{w}",
    "ph_f": r"\texttt{ph}$\to$\texttt{f}",
    "aspirate_h": r"drop \texttt{h} in \texttt{bh, dh, gh, jh, kh, ph, th, rh}",
}


def ablation():
    rows = read("e5_ablation.csv")
    lines = [r"\begin{tabular}{@{}rlccc@{}}", r"\toprule",
             r"Step & Rule added (greedy pass) & P & R & F1 \\", r"\midrule"]
    for preset, title in (("phonetic", "Phonetic preset"), ("skeleton", "Skeleton preset")):
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for r in rows:
            if r["preset"] == preset and r["status"] in ("", "KEPT"):
                name = "none (exact match)" if r["status"] == "" else RULE_TEX[r["rule"]]
                lines.append(f"{r['step']} & {name} & {num(r['P'])} & {num(r['R'])} & {num(r['F1'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_ablation.tex", lines)
    # best rejected candidate at the stopping step (to report the margin)
    for preset in ("phonetic", "skeleton"):
        pr = [r for r in rows if r["preset"] == preset]
        last = max(int(r["step"]) for r in pr)
        kept = [r for r in pr if r["status"] == "KEPT"]
        tried = [r for r in pr if int(r["step"]) == last and r["status"] == "tried"]
        best = max(tried, key=lambda r: float(r["F1"]))
        gain = float(best["F1"]) - float(kept[-1]["F1"])
        key = preset.capitalize()
        macro(f"{key}DevF", num(kept[-1]["F1"]))
        macro(f"{key}DevP", num(kept[-1]["P"]))
        macro(f"{key}DevR", num(kept[-1]["R"]))
        macro(f"{key}StopRule", r"\texttt{" + best["rule"].replace("_", r"\_") + "}")
        macro(f"{key}StopGain", f"{100 * gain:.2f}")
    base = [r for r in rows if r["status"] == ""][0]
    macro("ExactDevF", num(base["F1"]))
    macro("ExactDevR", num(base["R"]))
    loo = read("e5_leave_one_out.csv")
    top = max((r for r in loo if r["preset"] == "phonetic"), key=lambda r: float(r["F1_drop"]))
    macro("LooTopRule", r"\texttt{" + top["removed_rule"].replace("_", r"\_") + "}")
    macro("LooTopDrop", f"{100 * float(top['F1_drop']):.1f}")


# ---------------------------------------------------------------- E4a threshold (dev)
def k_dev():
    rows = read("e4a_k_dev.csv")
    scheds = ["k=0", "k=1", "k=2", "k=3", "scaled(0/1/2)", "scaled(1/2)"]
    head = ["$k{=}0$", "$k{=}1$", "$k{=}2$", "$k{=}3$", "0/1/2", "1/2"]
    lines = [r"\begin{tabular}{@{}l" + "c" * len(scheds) + "@{}}", r"\toprule",
             "Words & " + " & ".join(head) + r" \\", r"\midrule"]
    for words, label in (("raw", "raw (M7)"), ("phonetic", "phonetic (M9)")):
        best = max((r for r in rows if r["words"] == words), key=lambda r: float(r["F1"]))
        cells = []
        for s in scheds:
            r = next(r for r in rows if r["words"] == words and r["schedule"] == s)
            v = num(r["F1"])
            cells.append(rf"\textbf{{{v}}}" if r is best else v)
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_k_dev.tex", lines)
    g = {(r["words"], r["schedule"]): r for r in rows}
    macro("RawKoneDevF", num(g[("raw", "k=1")]["F1"]))
    macro("RawScaledDevF", num(g[("raw", "scaled(0/1/2)")]["F1"]))
    macro("PhoKoneDevF", num(g[("phonetic", "k=1")]["F1"]))
    macro("PhoKoneDevR", num(g[("phonetic", "k=1")]["R"]))


# ---------------------------------------------------------------- E1 / E1b accuracy (test)
ORDER = ["M1-M3", "M4", "M5", "M6", "M7", "M8", "M9"]
SHORT = {"M1-M3": "M1--M3 Exact (Naive/KMP/RK)", "M4": "M4 Soundex + KMP",
         "M5": "M5 Phonetic + KMP", "M6": "M6 Skeleton + KMP", "M7": "M7 Word edit DP",
         "M8": "M8 Sellers DP", "M9": "M9 Phonetic + edit DP"}


def accuracy():
    acc = {(r["protocol"], r["method"]): r for r in read("e1_accuracy.csv")}
    corp = {r["method"]: r for r in read("e1b_corpus_accuracy.csv")}
    best = {c: max(float(acc[("std", m)][c]) for m in ORDER) for c in ("P", "R", "F1")}
    bestv = max(float(acc[("var", m)]["F1"]) for m in ORDER)

    def b(v, top):
        return rf"\textbf{{{num(v)}}}" if abs(float(v) - top) < 5e-4 else num(v)

    cpq = defaultdict(list)
    for r in read("e1b_corpus_per_query.csv"):
        tp, fp = int(r["tp_occ"]), int(r["fp_occ"])
        if tp + fp:
            cpq[r["method"]].append(tp / (tp + fp))
    for m in corp:
        corp[m]["precision_macro"] = statistics.mean(cpq[m])
    lines = [r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{Lexicon text, std queries} & \multicolumn{2}{c}{var queries}"
             r" & \multicolumn{3}{c}{Real corpus (E1b)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(l){8-10}",
             r"Method & P & R & F1 & 95\% CI & F1 & 95\% CI & R$_\mathrm{occ}$ & P$_\mathrm{occ}$"
             r" & $\overline{\mathrm{P}}$ \\",
             r"\midrule"]
    for m in ORDER:
        a, v = acc[("std", m)], acc[("var", m)]
        c = corp.get(m)
        cc = (f"{num(c['recall_micro'])} & {num(c['precision_judged_micro'])} & {num(c['precision_macro'])}"
              if c else "-- & -- & --")
        lines.append(f"{SHORT[m]} & {b(a['P'], best['P'])} & {b(a['R'], best['R'])} & {b(a['F1'], best['F1'])}"
                     f" & [{num(a['F1_lo95'])}, {num(a['F1_hi95'])}] & {b(v['F1'], bestv)}"
                     f" & [{num(v['F1_lo95'])}, {num(v['F1_hi95'])}] & {cc} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_accuracy.tex", lines)
    for (proto, m), r in acc.items():
        key = proto.capitalize() + m.replace("-", "")
        for c in ("P", "R", "F1"):
            macro(f"{key}{c}", num(r[c]))
        macro(f"{key}Lo", num(r["F1_lo95"]))
        macro(f"{key}Hi", num(r["F1_hi95"]))
    macro("NQueries", intc(next(iter(acc.values()))["queries"]))
    macro("ExactMissPct", f"{100 * (1 - float(acc[('std', 'M1-M3')]['R'])):.1f}")
    for m, r in corp.items():
        key = "Corp" + m.replace("-", "")
        macro(key + "R", num(r["recall_micro"]))
        macro(key + "Rmacro", num(r["recall_macro"]))
        macro(key + "P", num(r["precision_judged_micro"]))
        macro(key + "Unj", f"{100 * float(r['unjudged_share']):.1f}")
        macro(key + "Pmacro", num(r["precision_macro"]))
    macro("NCorpusQueries", intc(next(iter(corp.values()))["queries"]))
    fps = sorted((int(r["fp_occ"]) for r in read("e1b_corpus_per_query.csv") if r["method"] == "M5"),
                 reverse=True)
    macro("CorpMFiveTopTenFP", f"{100 * sum(fps[:10]) / sum(fps):.1f}")
    macro("CorpRelOcc", intc(next(iter(corp.values()))["relevant_occ"]))
    # per-query difference M5 - M7 (std), paired bootstrap
    pq = defaultdict(dict)
    for r in read("e1_per_query.csv"):
        if r["protocol"] == "std":
            pq[r["group"]][r["method"]] = float(r["F1"])
    from common import bootstrap_ci
    for a_, b_ in (("M5", "M7"), ("M6", "M7"), ("M5", "M6")):
        d = [v[a_] - v[b_] for v in pq.values()]
        lo, hi = bootstrap_ci(d)
        macro(f"Diff{a_}{b_}", num(statistics.mean(d)))
        macro(f"Diff{a_}{b_}Lo", num(lo))
        macro(f"Diff{a_}{b_}Hi", num(hi))
    # short-query precision (H3): queries with m <= 4
    rows = [r for r in read("e1_per_query.csv") if r["protocol"] == "std"]
    for m in ("M7", "M8", "M6", "M5"):
        short = [float(r["P"]) for r in rows if r["method"] == m and len(r["query"]) <= 4]
        long_ = [float(r["P"]) for r in rows if r["method"] == m and len(r["query"]) >= 7]
        macro(f"ShortP{m}", num(statistics.mean(short)))
        macro(f"LongP{m}", num(statistics.mean(long_)))
    macro("NShort", intc(sum(1 for r in rows if r["method"] == "M7" and len(r["query"]) <= 4)))
    macro("NLong", intc(sum(1 for r in rows if r["method"] == "M7" and len(r["query"]) >= 7)))


def k_test():
    rows = read("e4b_k_test.csv")
    g = {(r["protocol"], r["method"], r["schedule"]): r for r in rows}
    scheds = ["k=0", "k=1", "k=2", "k=3"]
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r"Method & $k{=}0$ & $k{=}1$ & $k{=}2$ & $k{=}3$ \\", r"\midrule"]
    for m in ("M7", "M8", "M9"):
        cells = []
        for s in scheds:
            r = g[("std", m, s)]
            cells.append(f"{num(r['F1'])} ({num(r['R'], 2)})")
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_k_test.tex", lines)


# ---------------------------------------------------------------- E7 Rabin-Karp collisions
def spurious():
    rows = read("e7_spurious_hits.csv")
    lines = [r"\begin{tabular}{@{}rrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Roman Urdu} & \multicolumn{2}{c}{English} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"$q$ & spurious & expected & spurious & expected \\", r"\midrule"]
    by = defaultdict(dict)
    for r in rows:
        by[int(r["q"])][r["language"]] = r
    for q in sorted(by):
        u, e = by[q]["Roman Urdu"], by[q]["English"]
        qs = intc(q) if q < 10**6 else r"$10^9{+}7$"
        lines.append(f"{qs} & {intc(u['spurious'])} & {intc(round(float(u['expected_if_uniform'])))}"
                     f" & {intc(e['spurious'])} & {intc(round(float(e['expected_if_uniform'])))} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_spurious.tex", lines)
    macro("RKChars", intc(rows[0]["n_chars"]))
    macro("RKWindows", intc(by[101]["Roman Urdu"]["windows"]))
    macro("RKPatterns", rows[0]["patterns"])


# ---------------------------------------------------------------- E8 errors
def errors():
    rows = read("e8_error_categories.csv")
    cats = ["vowels only", "vowels + h", "consonant added/dropped", "consonant substituted"]
    g = {(r["method"], r["error"], r["category"]): r for r in rows}
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Misses} & \multicolumn{2}{c}{False positives} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"Edits between query and word & M5 & M7 & M5 & M7 \\", r"\midrule"]
    tot = {}
    for m in ("M5", "M7"):
        for e in ("miss", "false positive"):
            tot[(m, e)] = sum(int(r["count"]) for r in rows if r["method"] == m and r["error"] == e)
    for c in cats:
        cells = []
        for e in ("miss", "false positive"):
            for m in ("M5", "M7"):
                r = g.get((m, e, c))
                cells.append(f"{100 * float(r['share']):.1f}\\%" if r else "0.0\\%")
        lines.append(f"{c} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append("total errors & " + " & ".join(intc(tot[(m, e)]) for e in ("miss", "false positive")
                                                for m in ("M5", "M7")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_errors.tex", lines)
    for (m, e, c), r in g.items():
        key = f"Err{m}{'Miss' if e == 'miss' else 'FP'}{''.join(w.capitalize() for w in c.replace('/', ' ').replace('+', ' ').split())}"
        macro(key, f"{100 * float(r['share']):.1f}")


# ---------------------------------------------------------------- runtime
THEORY = {"Naive": "$O((n{-}m{+}1)m)$", "KMP": "$O(n{+}m)$", "Rabin-Karp": "$O(n{+}m)$ exp.",
          "Soundex+KMP": "$O(n{+}m)$", "Phonetic+KMP": "$O(n{+}m)$", "Phonetic+Rabin-Karp": "$O(n{+}m)$ exp.",
          "Skeleton+KMP": "$O(n{+}m)$", "Word DP": "$O(nm)$", "Word DP+LF": "$O(nm)$",
          "Norm+Word DP": "$O(nm)$", "Sellers": "$O(nm)$", "Normalise text": "$O(n)$",
          "Tokenise": "$O(n)$"}
RT_LABEL = {"Word DP+LF": "Word DP + length filter", "Norm+Word DP": "Phonetic + word DP (M9)",
            "Normalise text": "normalize text (once)", "Tokenise": "tokenize text (once)",
            "Phonetic+Rabin-Karp": "Phonetic + Rabin--Karp", "Rabin-Karp": "Rabin--Karp"}


def runtime():
    e2 = read("e2_runtime_vs_n.csv")
    import math
    pts = defaultdict(list)
    for r in e2:
        pts[r["method"]].append((math.log(int(r["n_chars"])), math.log(float(r["seconds"]))))
    slopes = {}
    for m, xy in pts.items():  # least-squares slope of log t on log n
        mx, my = statistics.mean(x for x, _ in xy), statistics.mean(y for _, y in xy)
        slopes[m] = sum((x - mx) * (y - my) for x, y in xy) / sum((x - mx) ** 2 for x, _ in xy)
    with open(RES / "e2_loglog_slopes.csv", "w", newline="") as f:
        csv.writer(f).writerows([("method", "loglog_slope"), *sorted(slopes.items())])
    nmax = max(int(r["n_chars"]) for r in e2)
    full = {r["method"]: float(r["seconds"]) for r in e2 if int(r["n_chars"]) == nmax}
    e6 = defaultdict(list)
    for r in read("e6_query_time.csv"):
        e6[r["method"]].append(float(r["seconds"]))
    lines = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"Method & Bound & slope & full corpus (s) & E6 (ms) \\", r"\midrule"]
    for m in ["Naive", "KMP", "Rabin-Karp", "Soundex+KMP", "Phonetic+KMP", "Phonetic+Rabin-Karp",
              "Skeleton+KMP", "Word DP", "Word DP+LF", "Norm+Word DP", "Sellers", "Tokenise",
              "Normalise text"]:
        sl = f"{slopes[m]:.2f}" if m in slopes else "--"
        q = f"{1000 * statistics.mean(e6[m]):.1f}" if m in e6 else "--"
        lines.append(f"{RT_LABEL.get(m, m.replace('+', ' + '))} & {THEORY[m]} & {sl} & {full[m]:.2f} & {q} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_runtime.tex", lines)
    for m, t in full.items():
        macro("Full" + "".join(ch for ch in m if ch.isalnum()), f"{t:.2f}")
    for m, v in e6.items():
        macro("Q" + "".join(ch for ch in m if ch.isalnum()), f"{1000 * statistics.mean(v):.1f}")
    macro("FullN", intc(nmax))
    macro("SellersCorpusHours", f"{full['Sellers'] * 2000 / 3600:.0f}")
    search = [v for m, v in slopes.items() if m not in ("Tokenise", "Normalise text")]
    macro("SlopeMin", f"{min(search):.2f}")
    macro("SlopeMax", f"{max(search):.2f}")
    macro("SlopeTokenise", f"{slopes['Tokenise']:.2f}")
    e3 = read("e3_runtime_vs_m.csv")
    adv = {(r["input"], r["method"], int(r["m"])): float(r["seconds"]) for r in e3 if r["input"] != "natural"}
    for case, tag in (("a^(m-1)b", "Mis"), ("a^m", "All")):
        for meth in ("Naive", "KMP", "Rabin-Karp"):
            k = "".join(ch for ch in meth if ch.isalnum())
            macro(f"Adv{tag}{k}Three", f"{adv[(case, meth, 3)]:.3f}")
            macro(f"Adv{tag}{k}Fifteen", f"{adv[(case, meth, 15)]:.3f}")
            macro(f"Adv{tag}{k}Ratio", f"{adv[(case, meth, 15)] / adv[(case, meth, 3)]:.1f}")
    nat = {(r["method"], int(r["m"])): float(r["seconds"]) for r in e3 if r["input"] == "natural"}
    for meth in ("Naive", "KMP", "Rabin-Karp", "Word DP", "Sellers", "Phonetic+KMP"):
        k = "".join(ch for ch in meth if ch.isalnum())
        macro(f"Nat{k}Ratio", f"{nat[(meth, 15)] / nat[(meth, 3)]:.1f}")
    q = {m: statistics.mean(v) for m, v in e6.items()}
    macro("SpeedupDP", f"{q['Word DP'] / q['Phonetic+KMP']:.0f}")
    macro("SpeedupLF", f"{q['Word DP+LF'] / q['Phonetic+KMP']:.0f}")
    macro("SpeedupSellers", f"{q['Sellers'] / q['Phonetic+KMP']:.0f}")
    macro("LFGain", f"{q['Word DP'] / q['Word DP+LF']:.1f}")
    macro("RKoverKMP", f"{q['Rabin-Karp'] / q['KMP']:.1f}")
    macro("NormInKMPQueries", f"{full['Normalise text'] / full['KMP']:.0f}")
    macro("NatDPAtThree", f"{nat[('Word DP', 3)]:.2f}")
    macro("NatDPAtFifteen", f"{nat[('Word DP', 15)]:.2f}")
    e3b = {(r["method"], int(r["m"])): float(r["seconds"]) for r in read("e3b_large_m.csv")}
    ms = sorted({m for _, m in e3b})
    macro("BigRabinKarpLo", f"{e3b[('Rabin-Karp', ms[0])]:.3f}")
    macro("BigRabinKarpHi", f"{e3b[('Rabin-Karp', ms[-1])]:.3f}")
    macro("BigKMPLo", f"{min(e3b[('KMP', m)] for m in ms):.3f}")  # KMP: range over all m
    macro("BigKMPHi", f"{max(e3b[('KMP', m)] for m in ms):.3f}")
    macro("BigMLo", intc(ms[0]))
    macro("BigMHi", intc(ms[-1]))
    pre = read("e6_preprocessing.csv")[0]
    macro("PrepLexicon", f"{1000 * float(pre['seconds']):.0f}")


# ---------------------------------------------------------------- motivating example
def zindagi():
    from romansearch.approx import levenshtein
    from romansearch.normalize import PHONETIC, SKELETON, normalize, soundex
    counts = Counter((PROC / "corpus_clean.txt").read_text().split())
    groups = {**load_groups("dev"), **load_groups("test")}
    gold = set(groups["zindagi"])
    q = "zindagi"
    crit = {"E": lambda w: w == q,
            "S": lambda w: normalize(w, PHONETIC) == normalize(q, PHONETIC),
            "K": lambda w: normalize(w, SKELETON) == normalize(q, SKELETON),
            "D": lambda w: abs(len(w) - len(q)) <= 1 and levenshtein(q, w) <= 1}
    cand = [w for w in counts if any(f(w) for f in crit.values()) or w in gold]
    cand.sort(key=lambda w: (-counts[w], w))
    total = sum(counts[w] for w in gold)
    lines = [r"\begin{tabular}{@{}lrcccc@{}}", r"\toprule",
             r"Spelling & Count & Exact & Phonetic & Skeleton & Edit $k{=}1$ \\", r"\midrule"]
    for w in cand[:12]:
        mark = lambda f: r"\checkmark" if f(w) else ""  # noqa: E731
        name = rf"\word{{{w}}}" + ("" if w in gold else r"$^{\dagger}$")
        lines.append(f"{name} & {intc(counts[w])} & " + " & ".join(mark(crit[c]) for c in "ESKD") + r" \\")
    lines.append(r"\midrule")
    rec = []
    for c in "ESKD":
        hit = [w for w in counts if crit[c](w)]
        tp = sum(counts[w] for w in hit if w in gold)
        rec.append(f"{100 * tp / total:.0f}\\%")
    lines.append(r"recall (gold occ.) & " + intc(total) + " & " + " & ".join(rec) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_zindagi.tex", lines)
    macro("ZinTotal", intc(total))
    macro("ZinExact", intc(counts[q]))
    macro("ZinCorpusSpellings", str(sum(1 for w in gold if counts[w])))


# ---------------------------------------------------------------- facts quoted in the text
def facts():
    from romansearch.approx import levenshtein
    test, dev = load_groups("test"), load_groups("dev")
    voc = [w for v in test.values() for w in v]
    near = [w for w in voc if abs(len(w) - 3) <= 1 and levenshtein("kal", w) <= 1]
    macro("KalNeighbours", str(len(near)))
    macro("KalRelevant", str(sum(1 for w in near if w in set(test["kal"]))))
    counts = Counter((PROC / "corpus_clean.txt").read_text().split())
    present = [g for g, ws in test.items() if any(counts[w] for w in ws)]
    top = sum(1 for g in present if counts[g] == max(counts[w] for w in test[g]))
    macro("StdIsTopShare", f"{100 * top / len(present):.1f}")
    macro("NTestPresent", intc(len(present)))
    macro("SoundexCodes", intc(26 * 7 ** 3))
    # character comparisons per shift of the Naive matcher on natural text (E3 setting)
    T = " ".join((PROC / "corpus_clean.txt").read_text().split("\n")[:25000])
    P, comps = "zindagi", 0
    for i in range(len(T) - len(P) + 1):
        j = 0
        while j < len(P) and T[i + j] == P[j]:
            j += 1
        comps += min(j + 1, len(P))
    macro("NaiveCompsPerShift", f"{comps / (len(T) - len(P) + 1):.3f}")


def text_size():
    rows = read("e1c_text_size.csv")
    fr = sorted({float(r["distractor_fraction"]) for r in rows})
    g = {(float(r["distractor_fraction"]), r["method"]): r for r in rows}
    sp = {f: intc(next(r for r in rows if float(r["distractor_fraction"]) == f)["spellings"]) for f in fr}
    lines = [r"\begin{tabular}{@{}l" + "c" * len(fr) + "@{}}", r"\toprule",
             "Spellings & " + " & ".join(sp[f] for f in fr) + r" \\", r"\midrule"]
    for m in ["M1-M3", "M4", "M5", "M6", "M7"]:
        lines.append(f"{m.replace('-', '--')} & " + " & ".join(f"{num(g[(f, m)]['P'])} ({num(g[(f, m)]['F1'])})"
                                                   for f in fr) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_size.tex", lines)
    lo, hi = fr[0], fr[-1]
    for m in ["M4", "M5", "M6", "M7"]:
        k = "Size" + m
        macro(k + "PSmall", num(g[(lo, m)]["P"]))
        macro(k + "PFull", num(g[(hi, m)]["P"]))
    macro("SizeSmall", sp[lo])
    q = fr[1]
    macro("SizeQuarter", sp[q])
    macro("SizeMSixFQuarter", num(g[(q, "M6")]["F1"]))
    for m in ["M5", "M6", "M7"]:
        macro("Size" + m + "FSmall", num(g[(lo, m)]["F1"]))
    same = all(abs(float(g[(hi, m)]["F1"]) - float(r["F1"])) < 1e-12
               for m in ["M1-M3", "M4", "M5", "M6", "M7"]
               for r in read("e1_accuracy.csv") if r["protocol"] == "std" and r["method"] == m)
    assert same, "E1c at full size must reproduce E1 exactly"


def machine():
    mach = json.loads((RES / "machine.json").read_text())
    macro("MachineCPU", mach.get("cpu", "unknown CPU"))
    macro("MachineRAM", str(round(mach.get("ram_bytes", 0) / 2**30)))
    macro("MachinePython", mach["python"])


def write_macros():
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
    write("numbers.tex", ["% generated by experiments/tables.py -- do not edit"] + lines)


STEPS = [machine, zindagi, facts, text_size, data_stats, ablation, k_dev, accuracy, k_test, spurious, errors, runtime]

if __name__ == "__main__":
    for step in STEPS:
        try:
            step()
        except FileNotFoundError as e:  # experiment not run yet
            print("skipped", step.__name__, e.filename)
    write_macros()
    print("wrote", OUT)
