# RomanSearch: spelling-tolerant search for Roman Urdu

CS-251 Design and Analysis of Algorithms (Fall 2026) research project.
Team: Asma Imran, Huda Noor, Qurat ul Ain.

Roman Urdu has no standard spelling: *zindagi*, *zindagee*, *zindgi* and *zindagy*
are the same word, so exact string matching silently misses most occurrences.
We compare course algorithms (Naive, KMP, Rabin-Karp, edit-distance dynamic
programming, Sellers' approximate search) and linear-time normalization on
**accuracy** (precision / recall / F1 against a gold lexicon of attested spelling
variants) and **cost** (measured runtime against asymptotic bounds).

The paper is in [`paper/`](paper/) (`paper/main.pdf`); slides are in [`slides/`](slides/).

## Layout

```
romansearch/        algorithms, written from scratch (no library string search)
  exact.py          Naive, KMP (prefix function), Rabin-Karp (rolling hash)
  approx.py         Levenshtein (2-row DP, bounded variant), Sellers' approximate search
  normalize.py      greedy longest-match rewrite rules, rule presets chosen on dev, Soundex
  search.py         whole-word search over a text, maps hits back to tokens
scripts/get_data.py download raw data, build dev/test split (seed 42) and clean corpus
experiments/
  accuracy.py       E5 rule selection, E4 threshold k, E1 accuracy, E1b real-corpus check, E8 errors
  runtime.py        E2 time vs n, E3 time vs m (+ adversarial inputs), E6 per-query time, E7 RK collisions
  figures.py        paper figures -> paper/figures/
  tables.py         LaTeX tables and numbers -> paper/generated/
tests/              unit tests against the standard library and brute-force references
demo/search.py      command-line search over the corpus
results/            every CSV the paper reports
paper/              LaTeX source (IEEE conference format) and PDF
```

## Reproduce

Python 3.10+, matplotlib for figures; everything else is the standard library.

```
pip install -r requirements.txt
python run_all.py                     # data, tests, experiments, figures, tables
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Single steps: `python scripts/get_data.py`, `python -m unittest discover tests`,
`python experiments/accuracy.py [e5 e4a e1 e1b]`, `python experiments/runtime.py [e7 e3 e6 e2]`.

Demo:

```
python demo/search.py zindagi                    # phonetic normalization (default)
python demo/search.py zindagi --method exact
python demo/search.py zindagi --method skeleton
```

## Data

Raw data is downloaded by `scripts/get_data.py` from the original sources and is
not redistributed here (`data/raw/SHA256SUMS.json` records the files we used).

| Data | Use | Source |
|---|---|---|
| Roman Urdu gold standard of lexical variations (Khan & Karim, 2012), as released with Khan et al. (2022) | ground truth: 61,069 variant to standard-form pairs | github.com/abdulrafae/normalization |
| RomanUrdu-NLP-Sentiment-Corpus (M. K. Ahmad, 2026), Apache-2.0 | real text: 134,052 messages | huggingface.co/datasets/Inferencelab/RomanUrdu-NLP-Sentiment-Corpus |
| *Pride and Prejudice*, Project Gutenberg eBook #1342 | English control text for Rabin-Karp collisions | gutenberg.org |

Processing: gold entries containing characters other than a-z are dropped (the
release masks some letters with `_`); each standard form and its variants form a
group; groups are split 30 % dev / 70 % test with seed 42. All rule design and
parameter choice uses dev only; reported accuracy uses test only.

## Tests

```
python -m unittest discover tests
```

Exact matchers are checked against `re.finditer` on 2,000 random cases;
Levenshtein against a full-table DP; Sellers against brute force over all substrings.
