"""Inspect a trusted WCT MAT export without importing the training stack.

Read-only with respect to the input. All row coordinates are 0-based, stop exclusive.
CSV outputs contain record-level information. Keep them outside version control.
"""
import argparse
import csv
import hashlib
import itertools
from pathlib import Path
import re
import sys
import numpy as np
from scipy.io import loadmat, whosmat


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(root):
    root = Path(root).resolve()
    entries = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    seen = set()
    for line in entries:
        digest, name = line.split("  ", 1)
        p = (root / name).resolve()
        if root not in p.parents or name in seen or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid manifest entry")
        if not p.is_file() or sha(p) != digest:
            raise ValueError("Missing or changed file: " + name)
        seen.add(name)
    if not seen or not {p.relative_to(root).as_posix() for p in (root / 'data').glob('*.mat')} <= seen:
        raise ValueError("Empty manifest or unlisted MAT file")
    print("Verified {} manifest entries.".format(len(seen)))


def read_record(path):
    info = whosmat(str(path))
    expected = {"diagnosis": "char", "sampling_rate_hz": "int32", "rec": "double"}
    if len(info) != 3 or {k: t for k, shape, t in info} != expected:
        raise ValueError("Unexpected MAT fields or types in " + path.name)
    mat = loadmat(str(path))
    a = mat["rec"]
    label = str(mat["diagnosis"].item()).strip()
    hz = int(mat["sampling_rate_hz"].item())
    if (hz != 1000 or label not in ("SVT-A", "VT") or a.ndim != 2 or
            a.shape[1] != 12 or not len(a) or not np.isrealobj(a)):
        raise ValueError("Unexpected MAT content in " + path.name)
    return a, label, hz


def intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(s), int(e)) for s, e in edges.reshape(-1, 2)]


def window_counts(a, size=500):
    n, tail = divmod(len(a), size)
    valid = np.isfinite(a[:n*size].reshape(n, size, 12)).all(axis=(1, 2))
    return n, int(valid.sum()), tail


def aligned_pairs(data, cutoff=0.90):
    # Descriptive screen only. The prefix comparison does not search for shifts.
    for (i, a), (j, b) in itertools.combinations(data.items(), 2):
        n = min(len(a), len(b))
        good = np.isfinite(a[:n]).all(axis=1) & np.isfinite(b[:n]).all(axis=1)
        if good.sum() < 500:
            continue
        x, y = a[:n][good], b[:n][good]
        x1, y1 = x - x.mean(), y - y.mean()
        denom = np.sqrt((x1*x1).sum() * (y1*y1).sum())
        if denom == 0:
            continue
        r = (x1*y1).sum() / denom
        if r < cutoff:
            continue
        sd1, sd2 = x.std(0), y.std(0)
        err = ""
        if np.all(sd1 > 0) and np.all(sd2 > 0):
            err = float(np.max(np.abs((x-x.mean(0))/sd1 - (y-y.mean(0))/sd2)))
        yield (i, j, n, int(good.sum()), float(r), float(np.max(np.abs(x-y))), err)


def audit(folder):
    folder = Path(folder)
    paths = list(folder.glob("*.mat"))
    if not paths or any(not re.fullmatch(r"p[1-9][0-9]*\.mat", p.name) for p in paths):
        raise ValueError("Expected files named p1.mat, p2.mat, ... in the data directory")
    records, gaps, leads, labels, arrays = [], [], [], [], {}
    for p in sorted(paths, key=lambda x: int(x.stem[1:])):
        rid = p.stem
        a, label, hz = read_record(p)
        arrays[rid] = a
        finite = np.isfinite(a)
        bad = ~finite.all(1)
        spans = intervals(bad)
        for start, stop in spans:
            gaps.append((rid, start, stop, stop-start))
        for idx in range(12):
            vals = a[finite[:, idx], idx]
            stats = (vals.mean(), vals.std(ddof=0), vals.min(), vals.max()) if len(vals) else ("",)*4
            leads.append((rid, idx+1, len(vals), len(a)-len(vals), *stats))
        n, valid, tail = window_counts(a)
        labels.append((rid, label))
        diff = np.abs(np.diff(a, axis=0))
        boundary = np.arange(1, len(a)) % 250 == 0
        ratio = ""
        if np.isfinite(diff[boundary]).any() and np.isfinite(diff[~boundary]).any():
            med = np.nanmedian(diff[~boundary])
            if med > 0:
                ratio = float(np.nanmedian(diff[boundary]) / med)
        records.append(dict(record_id=rid, file="data/"+p.name, diagnosis=label,
                            label=int(label == "VT"), sampling_rate_hz=hz,
                            n_rows=len(a), n_leads=a.shape[1], nominal_seconds=len(a)/hz,
                            nonfinite_rows=int(bad.sum()), all_nan_rows=int(np.isnan(a).all(1).sum()),
                            nan_values=int(np.isnan(a).sum()), inf_values=int(np.isinf(a).sum()),
                            gap_count=len(spans), fixed_500=n, finite_500=valid,
                            nonfinite_500=n-valid, tail_rows=tail, jump_ratio_250=ratio,
                            sha256=sha(p)))
    pairs = list(aligned_pairs(arrays))
    return {"records.csv": (tuple(records[0]), [tuple(row.values()) for row in records]),
            "label.csv": (("record", "label"), labels),
            "gaps.csv": (("record_id", "start_row", "stop_row", "n_rows"), gaps),
            "lead_qc.csv": (("record_id", "column_1based", "finite_count", "nonfinite_count",
                            "mean", "sd_population", "minimum", "maximum"), leads),
            "similarity_flags.csv": (("record_a", "record_b", "prefix_rows", "compared_rows",
                                       "pearson_r", "max_abs_difference", "max_abs_z_difference"), pairs)}


def rows(table):
    keys, values = table
    return [dict(zip(keys, row)) for row in values]


def report(tables):
    records = rows(tables["records.csv"])
    for label in ["SVT-A", "VT", "All"]:
        group = [r for r in records if label == "All" or r["diagnosis"] == label]
        print(label, "records", len(group), *["{}={}".format(k, sum(r[k] for r in group))
            for k in ("n_rows", "nonfinite_rows", "fixed_500", "finite_500", "nonfinite_500", "tail_rows")])
    print("Records with nonfinite rows:", [r["record_id"] for r in records if r["nonfinite_rows"]])
    for pair in rows(tables["similarity_flags.csv"]):
        print("Review aligned signals", pair["record_a"], pair["record_b"], "r={:.12g}".format(pair["pearson_r"]))
    print("These IDs are record keys. Similarity does not establish patient identity.")
    print("Counts describe fixed windows, not the manuscript's R-peak-centered beats.")


def write_tables(folder, tables):
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    for name, (keys, data) in tables.items():
        with (folder / name).open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(keys)
            writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted folder containing data/p*.mat")
    parser.add_argument("--verify", action="store_true", help="Check all files listed in SHA256SUMS first")
    parser.add_argument("--out", type=Path, help="New directory for regenerated CSVs, outside the dataset")
    parser.add_argument("--strict", action="store_true", help="Exit 2 on missing data or similarity flags")
    args = parser.parse_args()
    if args.verify:
        verify(args.root)
    tables = audit(args.root / "data")
    label_file = args.root / "data" / "label.csv"
    if label_file.is_file():
        with label_file.open(encoding="utf-8-sig", newline="") as f:
            actual = [tuple(row) for row in csv.reader(f)]
        hdr, expected = tables["label.csv"]
        if not actual or actual[0] != hdr or sorted(actual[1:]) != sorted(expected):
            raise ValueError("label.csv disagrees with MAT contents")
    report(tables)
    if args.out:
        if args.root.resolve() in args.out.resolve().parents:
            raise ValueError("Use an output directory outside the dataset")
        write_tables(args.out, tables)
    if args.strict and (tables["gaps.csv"][1] or tables["similarity_flags.csv"][1]):
        print("Data quality review required.", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
