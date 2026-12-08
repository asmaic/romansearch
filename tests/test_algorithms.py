"""Correctness tests. Run:  python -m unittest discover tests"""
import itertools
import random
import re
import unittest

from romansearch.approx import levenshtein, levenshtein_bounded, sellers_search, word_dp_search
from romansearch.exact import kmp_search, naive_search, prefix_function, rabin_karp_search
from romansearch.normalize import CANDIDATES, PHONETIC, SKELETON, normalize, soundex

EXACT = [naive_search, kmp_search, rabin_karp_search]


def reference(T, P):  # overlapping occurrences via the standard library
    return [m.start() for m in re.finditer(f"(?={re.escape(P)})", T)] if P else []


def ref_levenshtein(a, b):  # textbook full-table DP, independent of the 2-row version
    D = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i, j in itertools.product(range(1, len(a) + 1), range(1, len(b) + 1)):
        D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    return D[-1][-1]


def ref_sellers(T, P, k):  # brute force: min distance over all substrings ending at j
    return [j for j in range(len(T))
            if min(ref_levenshtein(P, T[i:j + 1]) for i in range(j + 2)) <= k]


class TestExact(unittest.TestCase):
    def test_edge_cases(self):
        for f in EXACT:
            self.assertEqual(f("abc", ""), [])
            self.assertEqual(f("ab", "abc"), [])
            self.assertEqual(f("", "a"), [])
            self.assertEqual(f("aaaa", "aa"), [0, 1, 2])
            self.assertEqual(f("zindagi zindagee", "zindagi"), [0])
            self.assertEqual(f("abc", "abc"), [0])

    def test_random_vs_stdlib(self):
        rng = random.Random(0)
        for _ in range(2000):
            T = "".join(rng.choice("ab") for _ in range(rng.randint(0, 40)))
            P = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
            for f in EXACT:
                self.assertEqual(f(T, P), reference(T, P), (f.__name__, T, P))

    def test_prefix_function(self):
        self.assertEqual(prefix_function("ababaca"), [0, 0, 1, 2, 3, 0, 1])  # CLRS Fig. 32.11
        self.assertEqual(prefix_function("aaaa"), [0, 1, 2, 3])

    def test_rabin_karp_tiny_modulus_still_correct(self):
        rng = random.Random(1)
        T = "".join(rng.choice("abcd") for _ in range(500))
        st = {}
        self.assertEqual(rabin_karp_search(T, "abca", q=3, stats=st), reference(T, "abca"))
        self.assertGreater(st["spurious"], 0)  # q=3 must collide


class TestApprox(unittest.TestCase):
    def test_levenshtein(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("", "abc"), 3)
        self.assertEqual(levenshtein("zindagi", "zindgi"), 1)
        rng = random.Random(2)
        for _ in range(500):
            a = "".join(rng.choice("abc") for _ in range(rng.randint(0, 8)))
            b = "".join(rng.choice("abc") for _ in range(rng.randint(0, 8)))
            self.assertEqual(levenshtein(a, b), ref_levenshtein(a, b))
            self.assertEqual(levenshtein(a, b), levenshtein(b, a))
            for k in range(4):
                self.assertEqual(levenshtein_bounded(a, b, k), min(ref_levenshtein(a, b), k + 1))

    def test_sellers_vs_bruteforce(self):
        rng = random.Random(3)
        for _ in range(300):
            T = "".join(rng.choice("abc") for _ in range(rng.randint(0, 15)))
            P = "".join(rng.choice("abc") for _ in range(rng.randint(1, 4)))
            k = rng.randint(0, 2)
            self.assertEqual(sellers_search(T, P, k), ref_sellers(T, P, k))

    def test_sellers_k0_is_exact(self):
        T, P = "abcabcab", "cab"
        self.assertEqual([j - len(P) + 1 for j in sellers_search(T, P, 0)], reference(T, P))

    def test_length_filter_does_not_change_result(self):
        rng = random.Random(4)
        toks = ["".join(rng.choice("abc") for _ in range(rng.randint(1, 9))) for _ in range(300)]
        for k in range(4):
            self.assertEqual(word_dp_search(toks, "abcab", k),
                             word_dp_search(toks, "abcab", k, length_filter=True))


class TestNormalize(unittest.TestCase):
    def test_merges_known_variants(self):
        for group in [("zindagi", "zindagee", "zindagy"), ("nahi", "nahee", "nahii")]:
            self.assertEqual(len({normalize(w) for w in group}), 1, group)

    def test_idempotent_on_output_alphabet(self):
        for w in ["zindagi", "khubsurat", "waqt", "phir", "acha", "bohat"]:
            self.assertEqual(normalize(normalize(w)), normalize(w), w)

    def test_never_lengthens(self):  # used in the O(n + m) argument of the paper
        rng = random.Random(5)
        for _ in range(5000):
            w = "".join(rng.choice("abcdeghiknoqsuvwxyz") for _ in range(rng.randint(1, 12)))
            for rules in (PHONETIC, SKELETON, list(CANDIDATES)):
                self.assertLessEqual(len(normalize(w, rules)), len(w), (w, rules))

    def test_soundex(self):  # values from the US National Archives Soundex rules
        self.assertEqual(soundex("robert"), "R163")
        self.assertEqual(soundex("rupert"), "R163")
        self.assertEqual(soundex("tymczak"), "T522")
        self.assertEqual(soundex("pfister"), "P236")
        self.assertEqual(soundex("ashcraft"), "A261")


if __name__ == "__main__":
    unittest.main()
