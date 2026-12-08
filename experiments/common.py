"""Shared helpers for the experiments: data loading, metrics, query sampling."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
RES.mkdir(exist_ok=True)
SEED = 42


def load_groups(split):
    return json.loads((PROC / f"groups_{split}.json").read_text())


def queries(groups, protocol, rng):
    """[(group_key, query)]. 'std': the gold standard form. 'var': one other
    spelling of the group drawn at random (simulates a user typing a variant)."""
    out = []
    for g in sorted(groups):
        if protocol == "std":
            out.append((g, g))
        else:
            out.append((g, rng.choice([v for v in groups[g] if v != g])))
    return out


def prf(retrieved, relevant):
    """Precision, recall, F1 of one query (sets). Precision of an empty answer is 0."""
    tp = len(retrieved & relevant)
    p = tp / len(retrieved) if retrieved else 0.0
    r = tp / len(relevant) if relevant else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def macro(rows):
    """Mean of per-query (p, r, f) tuples."""
    n = len(rows)
    return tuple(sum(x[i] for x in rows) / n for i in range(3))


def bootstrap_ci(values, reps=1000, seed=SEED):
    """95% percentile bootstrap interval for the mean."""
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def write_csv(name, header, rows):
    import csv
    with open(RES / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", RES / name)
