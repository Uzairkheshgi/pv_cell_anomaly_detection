"""Train a defect segmenter on one split, then score it."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from pv_anomaly.config import Config
from pv_anomaly.data import (
    Tiles,
    crop,
    index_dataset,
    make_split,
    stitch,
    tile_positions,
)
from pv_anomaly.losses import CEDiceLoss, label_set_loss, median_frequency_weights
from pv_anomaly.metrics import evaluate, json_safe, report
from pv_anomaly.model import build_model


def resolve_device(name: str) -> torch.device:
    """Pick the device to run on.

    Args:
        name: "cpu", "cuda", or "auto" to use a GPU when one is present.

    Returns:
        The torch device.
    """
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> torch.Generator:
    """Seed Python, NumPy and PyTorch, on the CPU and every GPU.

    Args:
        seed: The training seed.

    Returns:
        A generator seeded the same way, for the sampler and the loaders.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker its own augmentation stream.

    Albumentations keeps its own generator and ignores global seeds. Without
    this, every worker gets a copy of the same generator, so all workers draw
    the same augmentations and repeat them every epoch. PyTorch gives each
    worker a different `initial_seed` each epoch, derived from the loader's
    generator, so this is reproducible when training is seeded and fresh
    when it is not.

    Args:
        worker_id: Index of the worker, unused; the seed already differs.
    """
    info = torch.utils.data.get_worker_info()
    info.dataset.transform.set_random_seed(torch.initial_seed() % 2**32)


def subsample(records, cfg):
    """used only for quick experiments, to reduce the number of images used.
    Cut the image list down for quick runs, keeping every split present.

    Args:
        records: All image/mask pairs.
        cfg: Run configuration; `max_images` sets the cap, None means no cap.

    Returns:
        The trimmed list. Records arrive train-first, so this takes a share from
        each split rather than the first N overall, which would leave a
        predefined split with no test side.
    """
    if not cfg.max_images:
        return records
    per_split = max(1, cfg.max_images // len(cfg.splits))
    kept = []
    for split in cfg.splits:
        in_split = [record for record in records if record.split == split]
        kept.extend(in_split[:per_split])
    return kept


def defect_sampler(
    dataset: Tiles, frac: float, generator: torch.Generator | None = None
) -> WeightedRandomSampler | None:
    """Build a sampler that draws defect tiles more often.

    Most tiles of a cell hold no defect, so picking tiles evenly would spend the
    epoch on empty background. This changes what the model sees; the loss weights
    change how it is penalised. Both are needed.

    Args:
        dataset: The training tiles.
        frac: Share of each batch to draw from defect tiles.
        generator: Random source for the draws, or None for the global one.

    Returns:
        A sampler, or None when there is nothing to rebalance.
    """
    n_defect = len(dataset.defect)
    if not frac or not n_defect or n_defect == len(dataset):
        return None
    weights = np.full(len(dataset), (1 - frac) / (len(dataset) - n_defect))
    weights[dataset.defect] = frac / n_defect
    return WeightedRandomSampler(
        torch.from_numpy(weights), len(dataset), replacement=True, generator=generator
    )


def aux_tiles(cfg: Config) -> tuple[Tiles, WeightedRandomSampler]:
    """Load the extra training data, using each dataset equally often.

    Args:
        cfg: Run configuration.

    Returns:
        The tiles, and their sampler.
    """
    records = index_dataset(
        cfg.aux_root, cfg.aux_splits, "images", "masks", "*.png", ""
    )
    tiles = Tiles(records, replace(cfg, copy_paste=0.0), train=True)
    splits = np.array([records[i].split for i, _, _ in tiles.tiles])
    weights = np.zeros(len(tiles))
    for split in cfg.aux_splits:
        weights[splits == split] = 1 / (splits == split).sum()
    return tiles, WeightedRandomSampler(torch.from_numpy(weights), len(tiles))


@contextmanager
def frozen_norm_stats(model):
    """Stop the extra data from changing the batch-norm averages.

    The model uses these averages at test time, so they should come only from
    our own images.
    """
    norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    momenta = [m.momentum for m in norms]
    for m in norms:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, momentum in zip(norms, momenta):
            m.momentum = momentum


def run_epoch(
    model, loader, loss_fn, optimizer, device, scaler, desc: str, aux_loss=None
) -> float:
    """Run one pass over a loader, training if an optimizer is given.

    Args:
        model: The segmentation model.
        loader: Batches of (image, mask).
        loss_fn: The loss.
        optimizer: Optimizer to step, or None to only measure.
        device: Where to run.
        scaler: Mixed-precision scaler, or None for full precision.
        desc: Label for the progress bar.
        aux_loss: Function that returns the loss on the extra data, or None.
            Not counted in the returned mean.

    Returns:
        Mean loss per tile.
    """
    training = optimizer is not None
    model.train(training)
    total_loss = tiles_seen = 0
    with torch.set_grad_enabled(training):
        for images, masks in tqdm(
            loader, desc=desc, leave=False, disable=not sys.stderr.isatty()
        ):
            images, masks = images.to(device), masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.autocast(device.type, dtype=torch.float16):
                    loss = loss_fn(model(images), masks)
                    extra = aux_loss() if aux_loss else 0
                if training:
                    scaler.scale(loss + extra).backward()
                    scaler.step(optimizer)
                    scaler.update()
            else:
                loss = loss_fn(model(images), masks)
                extra = aux_loss() if aux_loss else 0
                if training:
                    (loss + extra).backward()
                    optimizer.step()
            total_loss += loss.item() * len(images)
            tiles_seen += len(images)
    return total_loss / max(tiles_seen, 1)


@torch.no_grad()
def predict(model, dataset: Tiles, device, batch_size: int):
    """Predict whole images, one at a time, by tiling and rejoining.

    Scores are worked out on rejoined images rather than tiles, because
    overlapping tiles would count shared pixels more than once.

    Args:
        model: The trained model.
        dataset: Images to predict.
        device: Where to run.
        batch_size: Tiles per forward pass.

    Yields:
        (target, prediction, defect score) per image.
    """
    model.eval()
    cfg = dataset.cfg
    for record in dataset.records:
        image, target = dataset.image(record), dataset.mask(record)
        height, width = target.shape
        positions = tile_positions(height, width, cfg.tile, cfg.stride)
        logits = []
        for start in range(0, len(positions), batch_size):
            chunk = positions[start : start + batch_size]
            tiles = [
                dataset.transform(
                    image=crop(image, y, x, cfg.tile),
                    mask=np.zeros((cfg.tile, cfg.tile), np.uint8),
                )["image"]
                for y, x in chunk
            ]
            batch = (
                torch.from_numpy(np.stack(tiles).transpose(0, 3, 1, 2))
                .float()
                .to(device)
            )
            logits.extend(model(batch).float().cpu().numpy())
        probs = (
            torch.from_numpy(stitch(logits, positions, height, width))
            .softmax(0)
            .numpy()
        )
        # The defect score is the chance of any defect class, which for two
        # classes is simply "not background".
        score = (
            probs[list(cfg.defect_classes)].sum(0)
            if cfg.defect_classes
            else 1 - probs[0]
        )
        # Two classes get a tunable cut-off; more than two fall back to argmax.
        pred = (
            (score >= cfg.threshold)
            if cfg.num_classes == 2
            else probs.argmax(0)
        ).astype(np.uint8)
        yield target, pred, score


def train(cfg: Config) -> dict:
    """Train on one split and score the result.

    Writes the resolved settings, the split, the best checkpoint, and the scores
    into `cfg.run_dir`.

    Args:
        cfg: Run configuration.

    Returns:
        The test scores, as returned by `evaluate`.
    """
    device = resolve_device(cfg.device)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.run_dir / "config.yaml")
    print(f"[run] {cfg.run_dir}  device={device}")
    # Seed before anything random happens, including the decoder's weights.
    generator = None
    if cfg.train_seed is not None:
        generator = seed_everything(cfg.train_seed)
        print(f"[seed] training seed {cfg.train_seed}")

    records = index_dataset(
        cfg.root,
        cfg.splits,
        cfg.image_dir,
        cfg.mask_dir,
        cfg.image_glob,
        cfg.mask_suffix,
    )
    records = subsample(records, cfg)
    by_id = {r.image_id: r for r in records}
    train_ids, val_ids, test_ids = make_split(
        records, cfg.split_mode, cfg.n_folds, cfg.fold, cfg.val_frac, cfg.seed
    )
    (cfg.run_dir / "split.json").write_text(
        json.dumps({"train": train_ids, "val": val_ids, "test": test_ids}, indent=2)
    )

    sets = {
        "train": Tiles([by_id[i] for i in train_ids], cfg, train=True),
        "val": Tiles([by_id[i] for i in val_ids], cfg, train=False),
        "test": Tiles([by_id[i] for i in test_ids], cfg, train=False),
    }
    print(
        f"[data] {len(records)} images -> "
        + ", ".join(f"{k} {len(v.records)} ({len(v)} tiles)" for k, v in sets.items())
    )

    # Weights come from the training fold only; using the whole dataset would
    # leak test-set class statistics into the objective.
    weights = (
        median_frequency_weights(sets["train"].class_pixels())
        if cfg.class_weights
        else None
    )
    if weights is None:
        print("[data] class weights off")
    else:
        print(f"[data] class weights {[round(w, 2) for w in weights.tolist()]}")

    model = build_model(
        cfg.arch,
        cfg.encoder,
        cfg.encoder_weights,
        cfg.num_classes,
        cfg.line_length,
        cfg.line_square,
    ).to(device)
    loss_fn = CEDiceLoss(
        cfg.num_classes,
        weights,
        cfg.alpha,
        cfg.cldice_classes,
        cfg.cldice_weight,
        cfg.cldice_iters,
        cfg.cldice_add,
    ).to(device)
    if cfg.cldice_weight > 0 and cfg.cldice_classes:
        print(
            f"[loss] clDice on classes {list(cfg.cldice_classes)}, "
            f"weight {cfg.cldice_weight}, {cfg.cldice_iters} skeleton steps, "
            f"{'added to' if cfg.cldice_add else 'mixed with'} Dice"
        )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=cfg.patience // 2
    )
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    def loader(dataset, batch_size=cfg.batch_size, **kwargs):
        """Build a DataLoader with this run's shared settings."""
        return DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
            worker_init_fn=seed_worker,
            generator=generator,
            **kwargs,
        )

    if cfg.train_seed is not None:
        # With num_workers 0 the main process does the augmenting.
        sets["train"].transform.set_random_seed(cfg.train_seed)
    sampler = defect_sampler(sets["train"], cfg.defect_frac, generator)
    train_loader = loader(
        sets["train"],
        sampler=sampler,
        shuffle=sampler is None,
        drop_last=len(sets["train"]) >= cfg.batch_size,
    )
    val_loader = loader(sets["val"], shuffle=False)

    aux_loss = None
    if cfg.aux_root:
        aux_set, aux_sampler = aux_tiles(cfg)
        aux_sampler.generator = generator
        if cfg.train_seed is not None:
            aux_set.transform.set_random_seed(cfg.train_seed)
        aux_loader = loader(
            aux_set, cfg.aux_batch, sampler=aux_sampler, drop_last=True
        )
        print(f"[aux] {len(aux_set.records)} images from {list(cfg.aux_splits)}")

        def endless():
            """Keep giving extra batches, starting again when they run out."""
            while True:
                yield from aux_loader

        batches = endless()

        def aux_loss():
            """Get the loss on the next extra batch."""
            images, masks = (t.to(device) for t in next(batches))
            with frozen_norm_stats(model):
                logits = model(images)
            return cfg.aux_weight * label_set_loss(
                logits, masks, cfg.aux_labels, cfg.aux_tolerance
            )

    best_loss, best_epoch = float("inf"), 0
    checkpoint, last = cfg.run_dir / "best.pt", cfg.run_dir / "last.pt"
    history = []
    start_epoch = 1

    if cfg.resume and last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best_loss, best_epoch = state["best_loss"], state["best_epoch"]
        history, start_epoch = state["history"], state["epoch"] + 1
        print(
            f"[resume] carrying on from epoch {start_epoch}, best so far {best_loss:.4f}"
        )

    for epoch in range(start_epoch, cfg.epochs + 1):
        started = time.time()
        train_loss = run_epoch(
            model,
            train_loader,
            loss_fn,
            optimizer,
            device,
            scaler,
            f"epoch {epoch}",
            aux_loss,
        )
        val_loss = run_epoch(model, val_loader, loss_fn, None, device, scaler, "val")
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"[{epoch:3d}/{cfg.epochs}] train {train_loss:.4f}  val {val_loss:.4f}  "
            f"lr {lr:.1e}  {time.time() - started:.0f}s"
        )
        # Written every epoch
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss, "lr": lr})
        (cfg.run_dir / "history.json").write_text(json.dumps(history, indent=2))
        # A broken loss comes out as "nan", and nan never counts as better than
        # anything. So without this we would save nothing and keep going for
        # nothing. Stop here instead and say why.
        if not math.isfinite(val_loss):
            print(f"[stop] val loss is {val_loss} -- lower lr, or set amp: false")
            break
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "config": cfg.as_dict()},
                checkpoint,
            )
        # best.pt is the model we score; last.pt also carries the optimizer, so
        # a run killed part way through can pick up where it stopped.
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_loss": best_loss,
                "best_epoch": best_epoch,
                "history": history,
            },
            last,
        )
        if val_loss >= best_loss and epoch - best_epoch >= cfg.patience:
            print(f"[stop] no improvement since epoch {best_epoch}")
            break

    if not checkpoint.exists():
        raise RuntimeError(
            f"no checkpoint written: no finite val loss in {cfg.epochs} epochs"
        )
    model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
    metrics = evaluate(
        predict(model, sets["test"], device, cfg.batch_size),
        cfg.num_classes,
        defects=cfg.defect_classes,
    )
    names = ["background"] + [f"class{i}" for i in range(1, cfg.num_classes)]
    print(f"\n=== test (best epoch {best_epoch}) ===\n{report(metrics, names)}")
    (cfg.run_dir / "metrics.json").write_text(json.dumps(json_safe(metrics), indent=2))
    return metrics


def main() -> None:
    """Read the config file, apply any command-line overrides, and train."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pvels.yaml"))
    parser.add_argument("--fold", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device")
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--train-seed", type=int, dest="train_seed")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    for key in ("fold", "epochs", "device", "resume", "train_seed"):
        if getattr(args, key) is not None:
            setattr(cfg, key, getattr(args, key))
    train(cfg)


if __name__ == "__main__":
    main()
