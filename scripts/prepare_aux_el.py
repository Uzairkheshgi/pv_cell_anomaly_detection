"""Prepare UCF-EL and PVEL-S as extra training data.

Saves images and masks to <out>/ucf_el and <out>/pvels. Uses only their
training images, never their test images.

Mask values:
    UCF-EL: 0 background, 1 crack, 2 contact, 3 interconnect, 4 corrosion
    PVEL-S: 5 background, 6 defect
    255: not labelled
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CELL = 256  # px; a Benchmark EL cell is about this wide


def ucf_el(image: Path, root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read one UCF-EL image and mask. Cells are already about the right size."""
    mask = cv2.imread(str(root / "annotations" / f"Annotated_{image.stem}.png"), 0)
    mask[mask == 128] = 255
    return cv2.imread(str(image), 0), mask


def pvels(image: Path, root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read one PVEL-S image and mask, shrunk to match Benchmark EL cells."""
    raw = cv2.imread(str(root / "label" / f"{image.stem}_mask.jpg"), 0)
    mask = np.where(raw > 127, 6, 5).astype(np.uint8)
    size = (CELL, CELL)
    return (
        cv2.resize(cv2.imread(str(image), 0), size, interpolation=cv2.INTER_AREA),
        cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST),
    )


def main() -> None:
    """Prepare both datasets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ucf", type=Path, default="data/ucf_el/training/data/train")
    parser.add_argument("--pvels", type=Path, default="data/pv_kaggle/PVEL_S/train")
    parser.add_argument("--out", type=Path, default="data/aux_el")
    args = parser.parse_args()

    for name, read, root, folder in (
        ("ucf_el", ucf_el, args.ucf, "images"),
        ("pvels", pvels, args.pvels, "defect"),
    ):
        out = args.out / name
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "masks").mkdir(exist_ok=True)

        def pack(path: Path) -> None:
            image, mask = read(path, root)
            cv2.imwrite(str(out / "images" / f"{path.stem}.png"), image)
            cv2.imwrite(str(out / "masks" / f"{path.stem}.png"), mask)

        paths = sorted((root / folder).iterdir())
        with ThreadPoolExecutor() as pool:
            list(pool.map(pack, paths))
        print(f"{name}: {len(paths)} images -> {out}")


if __name__ == "__main__":
    main()
