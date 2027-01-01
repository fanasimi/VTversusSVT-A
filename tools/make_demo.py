"""Generate random noise for software checks. These arrays have no physiological meaning."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.io import savemat


def generate(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(42)
    with (folder / "label.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["record", "label"])
        for i in range(1, 11):
            name = "p{}".format(i)
            label = "VT" if i % 2 == 0 else "SVT-A"
            writer.writerow([name, label])
            savemat(str(folder / (name + ".mat")),
                    dict(rec=rng.normal(size=(1000, 12)), diagnosis=label,
                         sampling_rate_hz=np.int32(1000)))
    print("Created 10 random arrays for testing only in", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New directory for dummy data")
    generate(parser.parse_args().folder)
