"""Refresh a dataset's integrity manifest after metadata-only edits.

Refuses unlisted files and changed data. Use the original private draft as the
starting point. A new signal export must first be audited and documented anew.
"""
import argparse
from pathlib import Path
import re
from audit_ecg import sha


def update(root):
    root = Path(root).resolve()
    target = root / "SHA256SUMS"
    allowed = {"README.md", "CITATION.cff", "metadata.json", "data_dictionary.csv"}
    files = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}
    if any(f.is_symlink() for f in root.rglob("*")):
        raise ValueError("Symlinks not supported")
    entries = {}
    for line in target.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name in entries or name not in files or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid manifest entry or missing file")
        current = sha(root / name)
        if name not in allowed and current != digest:
            raise ValueError("Unexpected data change in " + name)
        entries[name] = current
    if files != set(entries) | {"SHA256SUMS"} or not allowed <= entries.keys():
        raise ValueError("File list has changed. Check for extra or missing files.")
    temp = root / "SHA256SUMS.tmp"
    with temp.open("x", encoding="utf-8", newline="") as f:
        for name in sorted(entries):
            f.write(entries[name] + "  " + name + "\n")
    temp.replace(target)
    print("Updated", len(entries), "checksums. Review the data and metadata before release.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    update(parser.parse_args().root)
