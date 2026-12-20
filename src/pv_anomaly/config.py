"""Run settings, with defaults here and overrides in a YAML file."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    """Every setting for one run. Defaults here, overrides from YAML."""

    name: str = "pvels"
    out_dir: Path = Path("runs")
    device: str = "auto"

    # data
    root: Path = Path("data/pv_kaggle/PVEL_S")
    splits: tuple[str, ...] = ("train", "test")
    image_dir: str = "defect"
    mask_dir: str = "label"
    image_glob: str = "*.jpg"
    mask_suffix: str = "_mask"  # images 0000.jpg -> masks 0000_mask.jpg
    mask_threshold: int = 127
    mask_cache: int = 1024  # masks held in RAM, ~1 MB each; bounds growth
    num_classes: int = 2
    # Which class indices are defects, for the defect-tile sampler and the
    # size-recall report. Empty means everything above background counts.
    defect_classes: tuple[int, ...] = ()
    max_images: int | None = None  # debug aid; None uses all

    # Tile at native resolution instead of resizing: PVEL-S microcracks are a
    # few pixels wide and do not survive a resize to 224.
    tile: int = 512
    stride: int = 256
    # Resize whole images to this square size before tiling, for reproducing a
    # paper that trains at a fixed small input: Ramadan et al. use 160x160.
    # None keeps native resolution, which every result so far uses. Set tile
    # and stride to the same value so each image becomes one exact tile.
    resize: int | None = None

    # split: "predefined" honours the shipped train/test dirs (comparable with
    # published numbers); "cv" pools everything into k folds (error bars).
    split_mode: str = "predefined"
    n_folds: int = 5
    fold: int = 0
    val_frac: float = 0.15
    seed: int = 1337  # data split only; don't change
    # Training seed. Same seed = same run. None = random.
    train_seed: int | None = None

    # model
    arch: str = "unet"
    encoder: str = "resnet34"
    encoder_weights: str | None = "imagenet"
    # Length of oriented line filters (0°, 45°, 90°, 135°) in front of the
    # segmentation head, for thin defects. 0 is off.
    line_length: int = 0
    line_square: bool = False  # square kernels instead of lines; a control
    # Defect cut-off for 2-class runs, picked on val. 0.5 is the same as argmax.
    threshold: float = 0.5

    # optimisation
    alpha: float = 0.5  # loss = alpha * weighted CE + (1 - alpha) * Dice
    # clDice for thin classes (e.g. crack 14, gridline 15). The overlap term
    # becomes (1 - cldice_weight) * Dice + cldice_weight * clDice. 0 is off.
    cldice_classes: tuple[int, ...] = ()
    cldice_weight: float = 0.0
    cldice_iters: int = 5  # must exceed half the thickest line, in pixels
    # True keeps Dice at full weight and adds cldice_weight * clDice on top.
    cldice_add: bool = False
    # Median-frequency weights put background ~400x below the median class,
    # which on a 29-class run leaves no reason to get background right. False
    # weights every class equally.
    class_weights: bool = True
    epochs: int = 50
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 4
    patience: int = 10
    resume: bool = False  # pick up from last.pt if the run was interrupted
    defect_frac: float = 0.5  # share of each batch drawn from defect tiles

    # Chance per training tile of pasting one defect region of these classes,
    # cut from a training image, at a random place in the tile. 0 is off.
    copy_paste: float = 0.0
    copy_paste_classes: tuple[int, ...] = ()
    # Class a pasted region must land on, e.g. 0 for the cell surface. None
    # pastes anywhere.
    copy_paste_onto: int | None = None

    # Extra training data with different labels, made by
    # scripts/prepare_aux_el.py. Not used for val or test. None is off.
    aux_root: Path | None = None
    aux_splits: tuple[str, ...] = ()  # folders in aux_root, used equally
    # The classes each mask value can mean, in order from 0. Empty or
    # unlisted values are skipped.
    aux_labels: tuple[tuple[int, ...], ...] = ()
    aux_batch: int = 4  # extra tiles per training step
    aux_weight: float = 0.5
    aux_tolerance: int = 0  # px the extra outlines may be off

    @classmethod
    def load(cls, path: str | Path) -> Config:
        """Read a YAML file, filling in any setting it leaves out.

        Args:
            path: The YAML file to read.

        Returns:
            A Config with the file's values applied over the defaults.

        Raises:
            ValueError: If the file has a key that is not a setting, which
                catches typos like `epocs` instead of `epochs`.
        """
        raw = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        cfg = cls(**raw)
        cfg.root, cfg.out_dir = Path(cfg.root), Path(cfg.out_dir)
        cfg.splits = tuple(cfg.splits)
        cfg.defect_classes = tuple(cfg.defect_classes)
        cfg.cldice_classes = tuple(cfg.cldice_classes)
        cfg.copy_paste_classes = tuple(cfg.copy_paste_classes)
        cfg.aux_root = Path(cfg.aux_root) if cfg.aux_root else None
        cfg.aux_splits = tuple(cfg.aux_splits)
        cfg.aux_labels = tuple(tuple(classes) for classes in cfg.aux_labels)
        return cfg

    def as_dict(self) -> dict:
        """Return every setting as plain values, ready for YAML."""
        return {
            k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()
        }

    def save(self, path: Path) -> None:
        """Write every resolved setting to `path`, as a record of this run."""
        path.write_text(yaml.safe_dump(self.as_dict(), sort_keys=False))

    @property
    def run_dir(self) -> Path:
        """Return the folder this run writes its results to."""
        tag = "predefined" if self.split_mode == "predefined" else f"fold{self.fold}"
        return self.out_dir / f"{self.name}_{tag}"
