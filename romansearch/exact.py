"""Exact string matching: Naive, Knuth-Morris-Pratt, Rabin-Karp.

All functions return the list of 0-based shifts s such that T[s:s+m] == P.
Notation follows CLRS: n = len(T), m = len(P).
"""


def naive_search(T, P):
    """Brute-force matcher. Time O((n-m+1)*m) worst case, O(1) extra space."""
    n, m = len(T), len(P)
    if m == 0 or m > n:
        return []
    out = []
    for s in range(n - m + 1):
        j = 0
        while j < m and T[s + j] == P[j]:
            j += 1
        if j == m:
            out.append(s)
    return out


def prefix_function(P):
    """pi[q] = length of the longest proper prefix of P[:q+1] that is also its suffix.

    Time O(m) by the amortised argument: k rises by at most 1 per iteration and
    every iteration of the while-loop lowers it, so total decrements <= m.
    """
    m = len(P)
    pi = [0] * m
    k = 0
    for q in range(1, m):
        while k > 0 and P[k] != P[q]:
            k = pi[k - 1]
        if P[k] == P[q]:
            k += 1
        pi[q] = k
    return pi


def kmp_search(T, P):
    """Knuth-Morris-Pratt. Time O(n + m), space O(m). Never moves backwards in T."""
    n, m = len(T), len(P)
    if m == 0 or m > n:
        return []
    pi = prefix_function(P)
    out = []
    q = 0  # number of pattern characters matched so far
    for i in range(n):
        c = T[i]
        while q > 0 and P[q] != c:
            q = pi[q - 1]
        if P[q] == c:
            q += 1
        if q == m:
            out.append(i - m + 1)
            q = pi[q - 1]
    return out


def rabin_karp_search(T, P, base=256, q=1_000_000_007, stats=None):
    """Rabin-Karp with a rolling polynomial hash modulo the prime q.

    Expected time O(n + m) when spurious hits are rare; worst case O((n-m+1)*m)
    when every window's hash collides with the pattern's. If `stats` is a dict,
    the number of hash hits that failed verification is stored in
    stats["spurious"] and the number of windows in stats["windows"].
    """
    n, m = len(T), len(P)
    if m == 0 or m > n:
        if stats is not None:
            stats["spurious"], stats["windows"] = 0, 0
        return []
    h = pow(base, m - 1, q)  # weight of the leading character
    p = t = 0
    for i in range(m):
        p = (base * p + ord(P[i])) % q
        t = (base * t + ord(T[i])) % q
    out = []
    spurious = 0
    for s in range(n - m + 1):
        if p == t:
            if T[s:s + m] == P:  # explicit O(m) verification
                out.append(s)
            else:
                spurious += 1
        if s < n - m:
            t = (base * (t - ord(T[s]) * h) + ord(T[s + m])) % q
    if stats is not None:
        stats["spurious"], stats["windows"] = spurious, n - m + 1
    return out
