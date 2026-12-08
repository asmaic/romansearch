"""Rule-based phonetic normalization for Roman Urdu, plus American Soundex.

A rule is one left-to-right pass over the word.  Table rules are applied
greedily: at each position the longest matching pattern wins, its replacement
is emitted, and the scan jumps past it (no backtracking, no re-scanning of
output).  '^' and '$' anchor a pattern to the start / end of the word.
Each pass costs O(L * p) for a word of length L and longest pattern p, so for a
fixed rule set normalizing a text of length n is O(n).

CANDIDATES lists every rule we tried.  PHONETIC and SKELETON are the two rule
lists chosen by greedy forward selection on the DEV split only (experiment E5 in
experiments/accuracy.py, which re-derives them and checks they match).
"""

VOWELS = set("aeiouy")


def table_rule(table):
    lens = sorted({len(p) for p in table}, reverse=True)

    def apply(word):
        s = "^" + word + "$"
        out, i = [], 0
        while i < len(s):
            for L in lens:
                r = table.get(s[i:i + L])
                if r is not None:
                    out.append(r)
                    i += L
                    break
            else:
                out.append(s[i])
                i += 1
        return "".join(out).replace("^", "").replace("$", "")
    return apply


def squeeze(word):
    """Collapse every run of a repeated letter to one letter (nahiiii -> nahi)."""
    out = []
    for c in word:
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)


def drop_inner_vowels(word):
    """Keep the first letter, delete every later vowel (zindagi -> zndg)."""
    return word[:1] + "".join(c for c in word[1:] if c not in VOWELS)


CANDIDATES = {
    "long_vowels":   table_rule({"ee": "i", "ii": "i", "oo": "u", "uu": "u", "aa": "a"}),
    "squeeze":       squeeze,
    "final_vowel":   table_rule({"ay$": "e", "ae$": "e", "ai$": "e", "ey$": "e", "ei$": "e",
                                 "y$": "i", "ee$": "i"}),
    "q_k":           table_rule({"q": "k", "ck": "k", "c": "k"}),
    "v_w":           table_rule({"v": "w"}),
    "z_s":           table_rule({"z": "s", "x": "s"}),
    "ph_f":          table_rule({"ph": "f"}),
    "aspirate_h":    table_rule({"bh": "b", "dh": "d", "gh": "g", "jh": "j", "kh": "k",
                                 "ph": "p", "th": "t", "rh": "r"}),
    "u_o":           table_rule({"o": "u"}),
    "e_i":           table_rule({"e": "i"}),
    "inner_vowels":  drop_inner_vowels,
}

# Chosen on the dev split by experiments/accuracy.py (E5); see results/e5_ablation.csv.
PHONETIC = ["squeeze", "final_vowel", "e_i", "u_o", "long_vowels", "z_s"]
SKELETON = ["inner_vowels"]


def normalize(word, rules=None):
    """Lower-case `word` and apply the named rules (default: PHONETIC) in order."""
    word = word.lower()
    for name in (PHONETIC if rules is None else rules):
        word = CANDIDATES[name](word)
    return word


def normalize_text(text, rules=None):
    """Normalize a whitespace-separated text word by word (keeps single spaces)."""
    return " ".join(normalize(w, rules) for w in text.split())


_SOUNDEX = {**dict.fromkeys("bfpv", "1"), **dict.fromkeys("cgjkqsxz", "2"),
            **dict.fromkeys("dt", "3"), "l": "4", "m": "5", "n": "5", "r": "6"}


def soundex(word):
    """American Soundex: first letter + 3 digits. h/w do not separate equal codes,
    vowels do."""
    word = word.lower()
    if not word:
        return ""
    digits, last = [], _SOUNDEX.get(word[0], "")
    for c in word[1:]:
        if c in "hw":
            continue
        d = _SOUNDEX.get(c, "")
        if d and d != last:
            digits.append(d)
        last = d
    return (word[0].upper() + "".join(digits) + "000")[:4]
