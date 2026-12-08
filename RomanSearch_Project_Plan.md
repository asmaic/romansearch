# RomanSearch: Project Plan & Documentation

**Course:** CS-251 Design and Analysis of Algorithms (Fall 2026), Ms. Maryam Sajjad
**Type:** Research project (paper + code + presentation)
**Team:** Asma Imran · Huda Noor · Qurat ul Ain
**Final deadline:** Wednesday 16 December 2026, 11:59 PM (LMS: presentation + document + code)
**Presentations:** Weeks 16–17

---

## 0. Quick Summary

> Roman Urdu has no standard spelling. "zindagi", "zindagee", "zindagy" are the same word, but normal search (exact string matching) treats them as different, so results are silently missed.
>
> **We compare string-matching algorithms from the course on two things:**
> 1. **Accuracy:** how many spelling variants each one finds (recall / precision / F1)
> 2. **Speed:** how runtime grows with text size (theory vs. measured)
>
> **Our contribution:** a measured accuracy-vs-speed trade-off for Roman Urdu search, showing that a cheap *normalization step + linear-time KMP/Rabin-Karp* recovers most of the variants that expensive *edit-distance DP* finds, at a fraction of the cost.

---

## 1. Research Design

### 1.1 Problem Statement
Given a Roman Urdu query word `P` (length m) and a text `T` (length n), find all occurrences of `P` **and its spelling variants** in `T`.

### 1.2 Research Questions
| # | Question |
|---|---|
| **RQ1** | How many spelling variants do exact matchers (Naïve, KMP, Rabin-Karp) miss on Roman Urdu? |
| **RQ2** | How much recall does a rule-based **phonetic normalization** recover while keeping linear time O(n + m)? |
| **RQ3** | How does **edit-distance DP** (approximate matching, O(nm)) compare in recall, precision and runtime? |
| **RQ4** | Which method gives the best accuracy-per-second trade-off (Pareto front)? |
| **RQ5** (bonus) | Does Rabin-Karp's spurious-hit (hash collision) rate change on Roman Urdu vs English text? |

### 1.3 Hypotheses (write these in the paper, then confirm or reject)
- **H1:** Exact matchers find < 40% of variants (recall). *(Fill in the real number after running E1.)*
- **H2:** Normalization + KMP reaches most of edit-distance DP's recall with much lower runtime.
- **H3:** Edit-distance DP has the highest recall but the lowest precision on short words (e.g., "kal" vs "bal").
- **H4:** Measured runtimes follow theory: Naïve/DP grow ~ n·m; KMP/RK grow ~ n.

> A hypothesis being **rejected** is still a valid result. Report honestly.

### 1.4 Expected Contributions (list these in the Introduction)
1. First (to our knowledge) **algorithmic benchmark** of classic string-matching on Roman Urdu spelling variation. *(Check this claim again with a final literature search before submitting.)*
2. A simple, reproducible **normalization ruleset** for Roman Urdu with measured gains.
3. **Accuracy vs. complexity** trade-off analysis linking theory (Big-O) to measured results.
4. Open-source code + demo search tool.

---

## 2. Course Coverage (map to CLOs, so the instructor sees it)

| Course topic (outline) | Where it appears in our project | CLO |
|---|---|---|
| Naïve, Rabin-Karp, KMP (Week 13) | Exact-matching baselines | CLO1 |
| Dynamic Programming (Week 14) | Levenshtein edit distance + approximate substring search | CLO1, CLO2 |
| Asymptotic analysis (Weeks 1–2) | Big-O of every method, verified by runtime plots | CLO4 |
| Recurrence relations (Weeks 2–3) | Edit-distance recurrence, written and explained | CLO3 |
| Greedy (Week 10) | Normalization rules applied greedily (longest rule first) | CLO2 |
| Correctness analysis | KMP prefix function proof sketch, DP correctness (optimal substructure) | CLO4 |
| Choosing a technique | Final recommendation: which algorithm to use when | CLO2 |

---

## 3. Data

| Dataset | Use | Link |
|---|---|---|
| **RUWV-NSR** (Mudasar Ahmed, 2024): 5,244 Roman Urdu words, up to 5 spellings each (~19.5k variants) | **Ground truth** for accuracy (which spellings belong together) | https://data.mendeley.com/datasets/v5jfhsvtmd |
| **RomanUrdu-NLP-Sentiment-Corpus** (Inferencelab): 134,052 messages | **Large text** for runtime tests (scaling n) | https://huggingface.co/datasets/Inferencelab/RomanUrdu-NLP-Sentiment-Corpus |
| **UCI Roman Urdu Data Set** (Sharf, 2018): ~20k reviews | Second text corpus / sanity check | https://archive.ics.uci.edu/dataset/458 |
| Any English corpus (e.g., a Project Gutenberg book) | Control for RQ5 (English vs Roman Urdu) | gutenberg.org |

### 3.1 Data Tasks
- [ ] Download all datasets; record version, date, license in `data/README.md`
- [ ] Clean RUWV: lowercase, strip spaces/punctuation, drop empty cells, remove duplicate spellings within a group
- [ ] Build `variant_groups.json`: `{ "zindagi": ["zindagi","zindagee","zindagy",...], ... }`
- [ ] Remove groups with only 1 spelling (nothing to test)
- [ ] **Split groups 30% dev / 70% test** (fixed random seed = 42)
  - Dev set: used ONLY to design/tune normalization rules
  - Test set: used ONLY for final reported numbers (prevents "cheating" / overfitting)
- [ ] Clean the 134k corpus: lowercase, keep a-z, digits, spaces
- [ ] Make text-size subsets for scaling: 1k, 5k, 10k, 25k, 50k, 100k, 134k messages
- [ ] Write dataset statistics table (number of groups, avg variants per group, avg word length, corpus size in characters)

---

## 4. Methods (What We Implement)

All in **Python 3**, written **from scratch** (no library string-search in the methods themselves; libraries only for plotting/data).

| ID | Method | Type | Time Complexity | Space |
|---|---|---|---|---|
| M1 | Naïve matching | Exact | O((n − m + 1)·m) worst | O(1) |
| M2 | KMP | Exact | O(n + m) | O(m) |
| M3 | Rabin-Karp | Exact (hashing) | O(n + m) expected, O(n·m) worst | O(1) |
| M4 | Normalize + KMP | Variant-tolerant | O(n + m) (+ normalization, also linear) | O(n + m) |
| M5 | Normalize + Rabin-Karp | Variant-tolerant | O(n + m) expected | O(n + m) |
| M6 | Edit-distance DP (word level): Levenshtein against each word in text | Approximate | O(Σ m·wᵢ) ≈ O(n·m) | O(m) with 2-row trick |
| M7 | Approximate substring search (Sellers' DP) | Approximate | O(n·m) | O(m) |
| M8 (optional) | Normalize + edit distance (k = 1) | Hybrid | O(n·m) | O(m) |

### 4.1 Normalization Ruleset (design on DEV set only)
Apply to both query and text. Starting rules (tune these):

| Rule | Example |
|---|---|
| lowercase | Zindagi → zindagi |
| collapse 3+ repeated letters to 2 | zindageee → zindagee |
| `ee` → `i` | zindagee → zindagi |
| `oo` → `u` | khoob → khub |
| `aa` → `a` | baat → bat |
| final `y` → `i` | zindagy → zindagi |
| `ay`, `ae`, `ai` (word-final) → `e` | larkay / larkae → larke |
| `w` ↔ `v` → `w` | vaqt → waqt |
| `q` → `k` | waqt → wakt |
| `ph` → `f` | phir → fir |
| drop `h` after `d`/`t` when not meaningful (**test carefully**) | dhoond → doond |

- [ ] Apply rules **greedily, longest pattern first**, left to right (explain this as a greedy choice in the paper)
- [ ] Record every rule + its effect on dev recall (ablation table: add one rule at a time)
- [ ] Watch for **over-merging** (different words becoming the same, e.g., "bat" (talk) vs "bat"). Measure the precision drop.

### 4.2 Edit Distance Threshold k
- Short words cause false matches, so use a length-scaled threshold:
  `k = 0 if len ≤ 3; k = 1 if len 4–6; k = 2 if len ≥ 7`
- Also test fixed k = 1, 2, 3 and report the effect.

### 4.3 Key Pseudocode (put in paper)

**KMP prefix function**
```
compute_prefix(P):
  π[0] = 0; k = 0
  for q = 1 to m-1:
     while k > 0 and P[k] ≠ P[q]: k = π[k-1]
     if P[k] == P[q]: k = k + 1
     π[q] = k
  return π
```

**Edit distance recurrence (CLO3)**
```
D[i][0] = i,  D[0][j] = j
D[i][j] = min( D[i-1][j] + 1,            # deletion
               D[i][j-1] + 1,            # insertion
               D[i-1][j-1] + (a[i]≠b[j]) ) # substitution / match
```

**Sellers' approximate substring search** (pattern may start anywhere in text)
```
Same as above but D[0][j] = 0 for all j (free start in text).
Report position j whenever D[m][j] ≤ k.
```

---

## 5. Experiments

Record machine specs (CPU, RAM, OS, Python version). Run every timing **5 times and report the median**. Fix random seeds.

| ID | Experiment | Measure | Output |
|---|---|---|---|
| **E1** | Accuracy: for each test group, query with the canonical spelling, search a text built from all variant words (+ distractor words) | Recall, Precision, F1 per method | **Table 1** + bar chart |
| **E2** | Scaling with text size n (1k → 134k messages), fixed pattern | Runtime (ms) | **Line plot** (log-log), compare slopes with theory |
| **E3** | Scaling with pattern length m (3 → 15 chars) | Runtime | Line plot |
| **E4** | Effect of k on DP methods (k = 0…3) | Recall, Precision, Runtime | Plot / table |
| **E5** | Normalization ablation (add rules one by one) on DEV | Recall, Precision | **Table 2** |
| **E6** | Trade-off: F1 vs runtime for all methods | Pareto plot | **Key figure of the paper** |
| **E7** (bonus) | Rabin-Karp spurious hits: Roman Urdu vs English, different moduli | # spurious hits | Small table |
| **E8** | Error analysis: 20 misses + 20 false positives, categorized | Qualitative | **Table 3** |

### 5.1 Metric Definitions (put in paper)
- **Recall** = variants found / total variants in group
- **Precision** = correct matches / all matches returned
- **F1** = 2PR / (P + R)
- Report **macro-average** over all test groups.

---

## 6. Code Structure

```
romansearch/
├── README.md                 # how to install + run everything
├── requirements.txt          # pandas, matplotlib, (streamlit optional)
├── data/
│   ├── raw/                  # downloaded files (not edited)
│   ├── processed/            # variant_groups.json, corpus_*.txt
│   └── README.md             # sources, licenses, dates
├── src/
│   ├── exact.py              # naive, kmp, rabin_karp
│   ├── normalize.py          # ruleset + normalize()
│   ├── approx.py             # levenshtein, sellers_search
│   ├── evaluate.py           # recall/precision/F1
│   └── timing.py             # benchmarking helper (median of 5)
├── experiments/
│   ├── e1_accuracy.py ... e8_errors.py
├── tests/
│   └── test_*.py             # correctness tests vs Python's str.find / known cases
├── results/                  # CSVs + PNG figures produced by experiments
├── demo/
│   └── app.py                # small search UI (Streamlit or CLI)
└── paper/
    ├── paper.docx or .tex
    └── figures/
```

### 6.1 Code Quality Checklist
- [ ] Every algorithm has unit tests (compare exact matchers with Python `re.finditer` / `str.find`)
- [ ] Edge cases: empty pattern, pattern longer than text, repeated chars ("aaaa"), no match
- [ ] Comments + docstrings with complexity stated
- [ ] One command reproduces all results: `python run_all.py`
- [ ] No copied code without citation (SEECS zero-tolerance plagiarism policy)

---

## 7. Research Paper Structure

**Format:** IEEE conference template (2-column), **6–8 pages** + references. Ask the instructor if she wants a specific length.

| Section | Contents | Length |
|---|---|---|
| **Title** | RumiMatch — Spelling-Tolerant Search for Roman Urdu: An Accuracy–Efficiency Study of String-Matching Algorithms | — |
| **Abstract** | Problem, method, key numbers, conclusion (write LAST) | 150–200 words |
| **Keywords** | Roman Urdu, string matching, KMP, Rabin-Karp, edit distance, dynamic programming | — |
| **I. Introduction** | Why Roman Urdu matters, the "zindagi" problem, RQs, contributions list, paper outline | ~0.75 page |
| **II. Related Work** | (a) classic string matching (KMP, RK, Boyer-Moore), (b) approximate matching (Levenshtein, Sellers, Navarro survey), (c) Roman Urdu NLP/normalization (Rafae 2015, Khan 2020), (d) **gap**: no algorithmic accuracy-vs-cost benchmark | ~0.75 page |
| **III. Problem Definition** | Formal definitions: alphabet Σ, T, P, variant group, exact vs approximate match | ~0.25 page |
| **IV. Methods** | M1–M8, normalization rules table, pseudocode, edit-distance recurrence | ~1.5 pages |
| **V. Complexity & Correctness Analysis** | Big-O table, KMP amortized argument, DP optimal substructure, why normalization keeps O(n+m), RK worst case | ~0.75 page |
| **VI. Experimental Setup** | Datasets + stats table, dev/test split, hardware, metrics, repetitions | ~0.5 page |
| **VII. Results** | E1–E7 tables/figures, each answering an RQ | ~1.5 pages |
| **VIII. Discussion** | What results mean, error analysis (E8), when to use which method, hypotheses confirmed/rejected | ~0.5 page |
| **IX. Limitations & Future Work** | Rule set is hand-made, dataset coverage, no Urdu-script, future: bit-parallel (Myers 1999), learned normalization | ~0.25 page |
| **X. Conclusion** | 1 paragraph, key numbers | ~0.2 page |
| **References** | 12–20 references, IEEE style | — |

### 7.1 Required Figures & Tables
- [ ] Fig 1: Example of the problem ("zindagi" variants, exact search misses)
- [ ] Fig 2: Pipeline diagram (query → normalize → match → results)
- [ ] Fig 3: Runtime vs n (log-log) for all methods
- [ ] Fig 4: Runtime vs m
- [ ] Fig 5: **F1 vs runtime trade-off (Pareto)**
- [ ] Table 1: Complexity summary
- [ ] Table 2: Dataset statistics
- [ ] Table 3: Accuracy results (P / R / F1)
- [ ] Table 4: Normalization ablation
- [ ] Table 5: Error analysis categories

### 7.2 What Makes It a *Strong* Research Paper
- [ ] Clear research questions answered one by one in Results
- [ ] A **baseline** (exact matching) to compare against
- [ ] **Dev/test split** (no tuning on test data)
- [ ] Theory **and** experiment, and whether they agree
- [ ] Honest limitations + error analysis
- [ ] Every claim backed by a number, figure or citation
- [ ] Reproducible: code + data links + seeds
- [ ] Clean writing: no AI-sounding filler, consistent notation (n, m, k)

---

## 8. Starter Reference List (verify each before citing)

1. T. H. Cormen et al., *Introduction to Algorithms*, 4th ed., MIT Press, 2022. (course textbook)
2. D. E. Knuth, J. H. Morris, V. R. Pratt, "Fast pattern matching in strings," *SIAM J. Computing*, 6(2), 1977.
3. R. M. Karp, M. O. Rabin, "Efficient randomized pattern-matching algorithms," *IBM J. Res. Dev.*, 31(2), 1987.
4. R. S. Boyer, J. S. Moore, "A fast string searching algorithm," *CACM*, 20(10), 1977.
5. V. I. Levenshtein, "Binary codes capable of correcting deletions, insertions, and reversals," *Soviet Physics Doklady*, 10(8), 1966.
6. P. H. Sellers, "The theory and computation of evolutionary distances: pattern recognition," *J. Algorithms*, 1(4), 1980.
7. G. Navarro, "A guided tour to approximate string matching," *ACM Computing Surveys*, 33(1), 2001.
8. P. A. V. Hall, G. R. Dowling, "Approximate string matching," *ACM Computing Surveys*, 12(4), 1980.
9. A. Rafae et al., "An unsupervised method for discovering lexical variations in Roman Urdu informal text," *EMNLP*, 2015.
10. A. R. Khan et al., "A clustering framework for lexical normalization of Roman Urdu," *Natural Language Engineering*, 2020 (arXiv:2004.00088).
11. M. Faruqui et al., "Soundex-based translation correction in Urdu–English cross-language information retrieval," *IJCNLP Workshop*, 2011.
12. Z. Sharf, S. U. Rahman, "Performing natural language processing on Roman Urdu datasets," *IJCSNS*, 2018. (UCI dataset)
13. M. Ahmed, "Roman Urdu Word Variations and Normalized Sentiment Review Dataset (RUWV-NSR)," Mendeley Data, 2024, doi:10.17632/v5jfhsvtmd.
14. Inferencelab, "RomanUrdu-NLP-Sentiment-Corpus," Hugging Face.
15. G. Myers, "A fast bit-vector algorithm for approximate string matching based on dynamic programming," *JACM*, 46(3), 1999. (future work)

- [ ] Final literature search (Google Scholar: "Roman Urdu string matching", "Roman Urdu search", "Roman Urdu spelling variation retrieval") to confirm the gap and add any recent work.

---

## 9. Team Split (suggested; adjust as you like)

| Member | Owns | Also helps with |
|---|---|---|
| **Asma Imran** (lead) | Normalization ruleset (M4/M5), E5 ablation, paper: Intro, Related Work, Discussion, final edit | Slides |
| **Huda Noor** | Exact matchers (M1–M3), timing harness, E2/E3/E7 runtime experiments, paper: Methods + Complexity | Unit tests |
| **Qurat ul Ain** | Data cleaning + splits, DP methods (M6–M8), evaluation (E1/E4/E6/E8), paper: Setup + Results | Demo app |

**Shared:** GitHub repo, one Google Doc/Overleaf for the paper, daily 15-min check-in.

---

## 10. Timeline: 8 Days (8–16 Dec)

| Day | Date | Tasks | Done when |
|---|---|---|---|
| 1 | Tue 8 Dec | Post idea on LMS forum ✅ · create repo · download datasets · split work | Repo + data in `data/raw` |
| 2 | Wed 9 Dec | Clean data, build variant groups, dev/test split · implement M1–M3 + tests | Tests pass |
| 3 | Thu 10 Dec | Normalization (M4/M5) on dev set · implement M6/M7 + tests | All methods run on a toy example |
| 4 | Fri 11 Dec | Evaluation harness · run **E1, E4, E5** | Results CSVs saved |
| 5 | Sat 12 Dec | Run **E2, E3, E6, E7** · make all figures · E8 error analysis | All figures in `results/` |
| 6 | Sun 13 Dec | Demo app · **paper first draft** (all sections, rough) | Full draft exists |
| 7 | Mon 14 Dec | Revise paper · fill numbers · references · slides draft | Paper ~final |
| 8 | Tue 15 Dec | Proofread · check plagiarism/citations · rehearse presentation · README | Everything ready |
| — | **Wed 16 Dec** | **Submit before 11:59 PM:** paper (PDF), slides, code (zip / GitHub link) | Submitted |

> **Buffer rule:** if behind schedule, drop in this order: M8 → E7 → demo UI (keep CLI) → E3. Never drop E1, E2, E6.

---

## 11. Presentation (Weeks 16–17)

**~10 slides, ~10 minutes** (confirm time limit with instructor)

1. Title + team
2. The problem: "zindagi" demo (live or screenshot)
3. Research questions
4. Data
5. Methods (table with complexity)
6. Normalization rules (+ greedy choice)
7. Results: accuracy (Table/bar chart)
8. Results: runtime vs theory (log-log plot)
9. **Trade-off plot + recommendation** ("use X when…")
10. Limitations, future work, thank you / Q&A

- [ ] Live demo of search tool (have screenshots as backup)
- [ ] Each member presents a part
- [ ] Prepare answers: "Why not just use ML?", "Why is RK worst-case O(nm)?", "Why does KMP never move backwards in the text?", "How did you avoid overfitting rules?"

---

## 12. Final Submission Checklist (16 Dec)

- [ ] **Paper** (PDF, IEEE format, names + registration numbers, course code)
- [ ] **Presentation** (PPTX/PDF)
- [ ] **Code** (zip or GitHub link) with README, requirements, `run_all.py`
- [ ] Results CSVs + figures included
- [ ] All sources cited; no copied text or code (plagiarism policy)
- [ ] File names clean, e.g., `CS251_RomanSearch_Paper.pdf`
- [ ] One member submits (or each, per instructor's rule; check LMS)

---

## 13. Risks & Fixes

| Risk | Fix |
|---|---|
| Dataset download/format issues | Start with UCI dataset; build small manual variant list (~100 groups) as backup |
| Normalization merges different words | Measure precision; remove harmful rules; discuss in paper |
| DP too slow on 134k corpus | Use 2-row DP; run DP on subsets only and state it |
| Python timing noise | Median of 5 runs, same machine, close other apps |
| Not enough time for paper | Write Methods/Setup while experiments run (Day 4–5) |
| Novelty claim challenged | Phrase as "to our knowledge"; cite Roman Urdu NLP work and explain the difference (algorithmic benchmark vs. ML normalization) |

---

## 14. Definition of Done

- [ ] All 5 RQs answered with numbers
- [ ] Theory vs measured runtime compared for every method
- [ ] Clear final recommendation: *which algorithm to use for Roman Urdu search and why*
- [ ] Paper, slides, code submitted on time
