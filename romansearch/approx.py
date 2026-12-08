"""Approximate matching by dynamic programming (Levenshtein, Sellers)."""


def levenshtein(a, b):
    """Edit distance (unit-cost insert / delete / substitute).

    Recurrence: D[i][j] = min(D[i-1][j] + 1, D[i][j-1] + 1,
                              D[i-1][j-1] + [a[i] != b[j]]),
    D[i][0] = i, D[0][j] = j.  Time O(|a||b|), space O(min(|a|,|b|)) with two rows.
    """
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        prev = cur
    return prev[-1]


def levenshtein_bounded(a, b, k):
    """levenshtein(a, b) if it is <= k, otherwise k + 1.

    Same DP, but stops as soon as a whole row exceeds k: every path to D[|a|][|b|]
    crosses each row, so row minima never decrease.  Used to speed up the
    accuracy experiments; the runtime experiments time the plain version.
    """
    if abs(len(a) - len(b)) > k:
        return k + 1
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        if min(cur) > k:
            return k + 1
        prev = cur
    return prev[-1] if prev[-1] <= k else k + 1


def word_dp_search(tokens, P, k, length_filter=False):
    """Indices i with levenshtein(P, tokens[i]) <= k.  Time O(m * sum |w_i|).

    length_filter=True skips tokens with | |w| - m | > k. The result is unchanged
    because edit distance is at least the length difference; only time drops.
    """
    m = len(P)
    out = []
    for i, w in enumerate(tokens):
        if length_filter and abs(len(w) - m) > k:
            continue
        if levenshtein(P, w) <= k:
            out.append(i)
    return out


def sellers_distances(T, P):
    """Sellers (1980): d[j] = min edit distance between P and any substring of T
    ending at position j (0-based).  Same recurrence as Levenshtein but with
    D[0][j] = 0 (a match may start anywhere in T).  Time O(nm), space O(m)
    besides the output.
    """
    m = len(P)
    col = list(range(m + 1))  # column for the empty text prefix
    out = []
    for c in T:
        prev_diag = 0  # D[0][j-1]
        for i in range(1, m + 1):
            tmp = col[i]
            col[i] = min(tmp + 1, col[i - 1] + 1, prev_diag + (P[i - 1] != c))
            prev_diag = tmp
        out.append(col[m])
    return out


def sellers_search(T, P, k):
    """End positions j where P occurs in T with at most k edits."""
    if not P:
        return []
    return [j for j, d in enumerate(sellers_distances(T, P)) if d <= k]
