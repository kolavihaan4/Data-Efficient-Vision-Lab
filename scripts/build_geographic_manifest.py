#!/usr/bin/env python3
"""Build a deterministic geolocation manifest for EuroSAT.

Reads georeferencing metadata (CRS, size, bounds) of every GeoTIFF inside the
official EuroSAT_MS.zip directly from ZIP member bytes, projects each tile
centroid to EPSG:3035 (metres) and writes a CSV aligned row-for-row with
torchvision.datasets.ImageFolder over the RGB JPEG tree.

Output schema: sample_id,label,x_m,y_m   (sample_id = "Class/Class_123")

No RGB pixels are opened and no network access is performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import os
import re
import sys
import tempfile
import zipfile
from functools import cache
from pathlib import Path, PurePosixPath

import pyproj
import pyproj.network
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile

EXPECTED_SAMPLES = 27_000
OFFICIAL_MD5 = "091174add3c8e680a49244acf185b9f0"
TILE_SIZE = 64
TARGET_CRS = "EPSG:3035"
MAX_TIF_BYTES = 8 * 1024 * 1024  # real tiles are ~100 kB; guards against bogus members
COORD_DECIMALS = 2  # centimetres; absorbs float noise across platforms
# Generous EPSG:3035 box (metres) covering the EEA reference grid, including
# the Azores, Canaries, Iceland, northern Scandinavia, Cyprus and Turkey.
X_RANGE = (900_000.0, 7_400_000.0)
Y_RANGE = (900_000.0, 5_500_000.0)
# Extensions torchvision's ImageFolder would pick up besides .jpg.
OTHER_IMG_EXT = (".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")
STEM_RE = re.compile(r"[A-Za-z]+_\d+")


class ManifestError(Exception):
    pass


def check_stem(cls: str, stem: str, where: str) -> str:
    if not STEM_RE.fullmatch(stem) or stem.rsplit("_", 1)[0] != cls:
        raise ManifestError(f"unexpected file name for class {cls!r}: {where}")
    return f"{cls}/{stem}"


def scan_rgb(root: Path) -> dict[str, str]:
    """Return {sample_id: jpg filename} from the direct subfolders of root (names only)."""
    found: dict[str, str] = {}
    with os.scandir(root) as it:
        classes = sorted(e.name for e in it if e.is_dir())
    if len(classes) != 10:
        raise ManifestError(f"expected ten class folders in {root}, found {len(classes)}")
    for cls in classes:
        with os.scandir(root / cls) as it:
            for e in it:
                low = e.name.lower()
                where = f"{cls}/{e.name}"
                if e.is_dir():
                    raise ManifestError(f"nested directory in RGB class folder: {where}")
                if low.endswith(OTHER_IMG_EXT) or (
                    low.endswith(".jpg") and not e.name.endswith(".jpg")
                ):
                    raise ManifestError(f"non-.jpg image in RGB class folder: {where}")
                if not e.name.endswith(".jpg"):
                    continue  # ImageFolder ignores it too
                sid = check_stem(cls, e.name[:-4], where)
                if sid in found:
                    raise ManifestError(f"duplicate RGB sample id: {sid}")
                found[sid] = e.name
    return found


def scan_archive(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """Return {sample_id: ZipInfo} for every .tif member (class = parent folder name)."""
    found: dict[str, zipfile.ZipInfo] = {}
    for info in zf.infolist():
        if info.is_dir() or not info.filename.lower().endswith(".tif"):
            continue
        parts = PurePosixPath(info.filename).parts
        if len(parts) < 2:
            raise ManifestError(f"TIF member without class folder: {info.filename}")
        sid = check_stem(parts[-2], parts[-1][:-4], info.filename)
        if sid in found:
            raise ManifestError(f"duplicate TIF sample id: {sid}")
        if not 0 < info.file_size <= MAX_TIF_BYTES:
            raise ManifestError(f"implausible size {info.file_size} for {info.filename}")
        found[sid] = info
    return found


def check_pairing(rgb: dict[str, str], tif: dict[str, zipfile.ZipInfo]) -> None:
    for name, ids in (("RGB", rgb), ("TIF", tif)):
        if len(ids) != EXPECTED_SAMPLES:
            raise ManifestError(f"expected {EXPECTED_SAMPLES} {name} samples, found {len(ids)}")
    only_rgb, only_tif = sorted(rgb.keys() - tif.keys()), sorted(tif.keys() - rgb.keys())
    if only_rgb or only_tif:
        raise ManifestError(
            f"RGB/TIF mismatch: {len(only_rgb)} RGB-only (e.g. {only_rgb[:3]}), "
            f"{len(only_tif)} TIF-only (e.g. {only_tif[:3]})"
        )


@cache
def transformer_for(crs_wkt: str) -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(crs_wkt, TARGET_CRS, always_xy=True)


def centroid_3035(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> tuple[float, float]:
    name = info.filename
    try:
        with MemoryFile(zf.read(info)) as mem, mem.open() as ds:
            crs, width, height, b = ds.crs, ds.width, ds.height, ds.bounds
    except (RasterioError, zipfile.BadZipFile, OSError) as exc:
        raise ManifestError(f"cannot read raster metadata from {name}: {exc}") from exc
    if crs is None or not crs.is_valid:
        raise ManifestError(f"missing or invalid CRS in {name}")
    if (width, height) != (TILE_SIZE, TILE_SIZE):
        raise ManifestError(
            f"expected {TILE_SIZE}x{TILE_SIZE} raster, got {width}x{height} in {name}"
        )
    if not all(map(math.isfinite, b)) or b.left >= b.right or b.bottom >= b.top:
        raise ManifestError(f"invalid bounds {tuple(b)} in {name}")
    try:
        x, y = transformer_for(crs.to_wkt()).transform(
            (b.left + b.right) / 2.0, (b.bottom + b.top) / 2.0, errcheck=True
        )
    except pyproj.exceptions.ProjError as exc:
        raise ManifestError(f"projection to {TARGET_CRS} failed for {name}: {exc}") from exc
    if not (
        math.isfinite(x)
        and math.isfinite(y)
        and X_RANGE[0] <= x <= X_RANGE[1]
        and Y_RANGE[0] <= y <= Y_RANGE[1]
    ):
        raise ManifestError(f"centroid ({x}, {y}) outside European extent for {name}")
    return x, y


def write_atomic(path: Path, payload: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def build(archive: Path, rgb_root: Path, output: Path, expected_md5: str) -> None:
    if not archive.is_file():
        raise ManifestError(f"archive not found: {archive}")
    if not rgb_root.is_dir():
        raise ManifestError(f"RGB root is not a directory: {rgb_root}")
    if not output.parent.is_dir():
        raise ManifestError(f"output directory does not exist: {output.parent}")
    if output.is_dir():
        raise ManifestError(f"output is a directory: {output}")

    pyproj.network.set_network_enabled(False)
    rgb = scan_rgb(rgb_root)

    with archive.open("rb") as fh:  # one handle: the bytes hashed are the bytes parsed
        md5 = hashlib.file_digest(fh, "md5").hexdigest()
        if md5 != expected_md5:
            raise ManifestError(f"archive MD5 mismatch: got {md5}, expected {expected_md5}")
        print(f"archive md5 {md5} (verified)", file=sys.stderr)
        fh.seek(0)
        try:
            with zipfile.ZipFile(fh) as zf:
                tif = scan_archive(zf)
                check_pairing(rgb, tif)
                classes = sorted({sid.split("/", 1)[0] for sid in rgb})
                label = {cls: i for i, cls in enumerate(classes)}
                # ImageFolder order: sorted class names, then sorted file names.
                order = sorted(rgb, key=lambda sid: (sid.split("/", 1)[0], rgb[sid]))
                buf = io.StringIO(newline="")
                writer = csv.writer(buf, lineterminator="\n")
                writer.writerow(["sample_id", "label", "x_m", "y_m"])
                for sid in order:
                    x, y = centroid_3035(zf, tif[sid])
                    writer.writerow(
                        [
                            sid,
                            label[sid.split("/", 1)[0]],
                            f"{x:.{COORD_DECIMALS}f}",
                            f"{y:.{COORD_DECIMALS}f}",
                        ]
                    )
        except zipfile.BadZipFile as exc:
            raise ManifestError(f"invalid ZIP archive {archive}: {exc}") from exc

    payload = buf.getvalue().encode("utf-8")
    write_atomic(output, payload)
    print(
        f"wrote {len(order)} rows, {len(classes)} classes, "
        f"{transformer_for.cache_info().currsize} source CRS",
        file=sys.stderr,
    )
    print(f"{hashlib.sha256(payload).hexdigest()}  {output}")


def md5_arg(value: str) -> str:
    value = value.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{32}", value):
        raise argparse.ArgumentTypeError("expected 32 hex characters")
    return value


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--archive", type=Path, required=True, help="local official EuroSAT_MS.zip")
    ap.add_argument(
        "--rgb-root",
        type=Path,
        required=True,
        help="directory whose direct subfolders hold the matching .jpg files",
    )
    ap.add_argument("--output", type=Path, required=True, help="CSV manifest to write")
    ap.add_argument(
        "--expected-md5",
        type=md5_arg,
        default=OFFICIAL_MD5,
        help="published archive MD5 (defaults to the pinned official value)",
    )
    args = ap.parse_args()
    try:
        build(args.archive, args.rgb_root, args.output, args.expected_md5)
    except (ManifestError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
