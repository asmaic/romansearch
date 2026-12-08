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


def macro(name, value):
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
        macro(f"{key}StopRule", best["rule"].replace("_", r"\_"))
        macro(f"{key}StopGain", f"{100 * gain:.2f}")
    base = [r for r in rows if r["status"] == ""][0]
    macro("ExactDevF", num(base["F1"]))
    macro("ExactDevR", num(base["R"]))
    loo = read("e5_leave_one_out.csv")
    top = max((r for r in loo if r["preset"] == "phonetic"), key=lambda r: float(r["F1_drop"]))
    macro("LooTopRule", top["removed_rule"].replace("_", r"\_"))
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


def write_macros():
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
    write("numbers.tex", ["% generated by experiments/tables.py -- do not edit"] + lines)


STEPS = [data_stats, ablation, k_dev]

if __name__ == "__main__":
    for step in STEPS:
        step()
    write_macros()
    print("wrote", OUT)
