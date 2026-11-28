"""Package only the Vision Lab source needed by the Google Colab notebook."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination .zip (must not already exist)")
    args = parser.parse_args()
    files = [ROOT / name for name in ("pyproject.toml", "README.md", "LICENSE")]
    for directory, pattern in (("src/vision_lab", "*.py"), ("experiments", "*.toml")):
        files.extend(sorted((ROOT / directory).glob(pattern)))
    for path in files:
        if not path.is_file() or path.is_symlink():
            parser.error(f"expected a regular project file: {path.relative_to(ROOT)}")
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(ROOT).as_posix())
    print(f"Wrote {args.output} ({len(files)} source/config files; no local data or credentials)")


if __name__ == "__main__":
    main()
