"""Word-level search over a space-separated text with the methods M1-M8.

Exact methods look for the delimited pattern " P " inside " w1 w2 ... wN ", so a
hit is a whole-word occurrence; hits are mapped back to token indices with a
binary search over token start offsets.
"""
from bisect import bisect_right

from .approx import levenshtein_bounded, sellers_distances
from .exact import kmp_search, naive_search, rabin_karp_search


class Text:
    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.string, self.starts = _join(self.tokens)

    def token_at(self, pos):
        return bisect_right(self.starts, pos) - 1

    def derived(self, f):
        """Text whose i-th token is f(tokens[i]) (used for normalized / Soundex views)."""
        return Text(f(w) for w in self.tokens)


def _join(tokens):
    starts, pos = [], 1
    for w in tokens:
        starts.append(pos)
        pos += len(w) + 1
    return " " + " ".join(tokens) + " ", starts


def whole_word(matcher, text, query):
    """Token indices whose word equals `query`, found by `matcher` on the raw string."""
    return {text.token_at(s + 1) for s in matcher(text.string, " " + query + " ")}


EXACT_MATCHERS = {"M1 Naive": naive_search, "M2 KMP": kmp_search, "M3 Rabin-Karp": rabin_karp_search}


def word_distances(tokens, query, kmax):
    """{token index: edit distance} for tokens within kmax of query."""
    out = {}
    for i, w in enumerate(tokens):
        d = levenshtein_bounded(query, w, kmax)
        if d <= kmax:
            out[i] = d
    return out


def sellers_token_distances(text, query, kmax):
    """{token index: best Sellers distance of a match ending inside that token}."""
    out = {}
    for j, d in enumerate(sellers_distances(text.string, query)):
        if d <= kmax:
            t = text.token_at(j)
            if t >= 0 and d < out.get(t, kmax + 1):
                out[t] = d
    return out

