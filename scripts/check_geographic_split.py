"""Audit every frozen geographic fold without training/evaluating a model."""

import argparse
import json
from pathlib import Path

from vision_lab.geographic import load_geographic_pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    audits = [load_geographic_pool(args.data_dir, fold)[1] for fold in (0, 1, 2)]
    print(json.dumps(audits, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
