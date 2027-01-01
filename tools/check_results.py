"""Recalculate pooled metrics from published-style counts or new LOPO fold output."""
import argparse
import csv
from pathlib import Path
from scipy.stats import beta


def metrics(tp, fn, fp, tn):
    if min(tp, fn, fp, tn) < 0:
        raise ValueError("Negative counts")
    def ratio(a, b):
        return a / b if b else None
    return {"accuracy": ratio(tp + tn, tp + fn + fp + tn),
            "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
            "F1": ratio(2*tp, 2*tp + fp + fn),
            "PPV": ratio(tp, tp + fp), "NPV": ratio(tn, tn + fn)}


def exact_ci(k, n):
    if n == 0:
        return None
    return (beta.ppf(.025, k, n-k+1) if k else 0.,
            beta.ppf(.975, k+1, n-k) if k < n else 1.)


def show(title, counts, patient=False):
    tp, fn, fp, tn = counts
    print(title, "TP, FN, FP, TN =", counts)
    pairs = {"accuracy": (tp+tn, sum(counts)), "sensitivity": (tp, tp+fn),
             "specificity": (tn, tn+fp), "PPV": (tp, tp+fp), "NPV": (tn, tn+fn)}
    for name, value in metrics(*counts).items():
        result = "undefined" if value is None else "{:.2%}".format(value)
        if patient and name in pairs and value is not None:
            result += " (exact 95% CI {:.2%} to {:.2%})".format(*exact_ci(*pairs[name]))
        print("  {}  {}".format(name, result))


def pool(rows):
    seen, folds = set(), set()
    total, votes = [0]*4, [0]*4
    ties = 0
    for row in rows:
        key = row["test_patients"].strip()
        fold = int(row["fold"])
        if not key or ";" in key or key in seen or fold < 1 or fold in folds:
            raise ValueError("Expected one unique held-out ID and fold per row")
        seen.add(key)
        folds.add(fold)
        c = [int(row[k]) for k in ("tp", "fn", "fp", "tn")]
        tp, fn, fp, tn = c
        if min(c) < 0 or sum(c) != int(row["n_test_segments"]) or bool(tp + fn) == bool(fp + tn):
            raise ValueError("Inconsistent counts or test class in fold {}".format(fold))
        total = [a+b for a, b in zip(total, c)]
        pos, neg = tp+fp, tn+fn
        if pos == neg:
            ties += 1
        else:
            votes[(0 if tp+fn else 2) + int(pos < neg)] += 1
    if not seen:
        raise ValueError("No folds")
    return total, votes, ties


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold-metrics", type=Path, help="Original script's LOPO cnnonly_fold_metrics.csv")
    args = p.parse_args()
    if args.fold_metrics:
        with args.fold_metrics.open(encoding="utf-8-sig", newline="") as f:
            segments, patients, ties = pool(csv.DictReader(f))
        show("Pooled segments in supplied folds", segments)
        if ties:
            print("Strict majority ties:", ties, "Patient summary withheld.")
        else:
            show("One vote per held-out ID in supplied folds", patients, True)
        print("Independence and completeness of test IDs require separate verification.")
    else:
        print("Arithmetic check of manuscript tables only. No model predictions generated.")
        show("Table 4, segments", [2082, 156, 28, 3417])
        show("Tables 5 and 6, patients", [7, 0, 0, 28], True)
