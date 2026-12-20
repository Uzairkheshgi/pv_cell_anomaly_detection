import json

import numpy as np
import torch

from pv_anomaly.train import frozen_norm_stats, train


def _run(cfg, tmp_path, name, seed):
    cfg.name, cfg.out_dir, cfg.train_seed = name, tmp_path / "runs", seed
    cfg.epochs, cfg.device, cfg.batch_size = 2, "cpu", 2
    cfg.encoder, cfg.encoder_weights, cfg.num_workers = "resnet18", None, 2
    metrics = train(cfg)
    history = json.loads((cfg.run_dir / "history.json").read_text())
    return metrics["iou"], [h["train"] for h in history]


def test_same_training_seed_repeats_the_run(cfg, tmp_path):
    a = _run(cfg, tmp_path, "a", 7)
    b = _run(cfg, tmp_path, "b", 7)
    assert a == b


def test_different_training_seeds_differ(cfg, tmp_path):
    a = _run(cfg, tmp_path, "a", 7)
    b = _run(cfg, tmp_path, "b", 8)
    assert a[1] != b[1]


def test_aux_data_changes_training_and_repeats(cfg, tmp_path, write):
    rng = np.random.default_rng(1)
    for split in ("x", "y"):
        for i in range(3):
            mask = np.zeros((128, 128), np.uint8)
            mask[50:60] = 1
            photo = rng.integers(0, 255, (128, 128), dtype=np.uint8)
            write(tmp_path / "aux" / split / "images" / f"{i}.png", photo)
            write(tmp_path / "aux" / split / "masks" / f"{i}.png", mask)
    plain = _run(cfg, tmp_path, "plain", 7)
    cfg.aux_root, cfg.aux_splits = tmp_path / "aux", ("x", "y")
    cfg.aux_labels, cfg.aux_batch = ((0,), (1,)), 2
    a = _run(cfg, tmp_path, "a", 7)
    b = _run(cfg, tmp_path, "b", 7)
    assert a == b
    assert a[1] != plain[1]


def test_aux_batches_leave_the_norm_stats_alone():
    norm = torch.nn.BatchNorm2d(2)
    with frozen_norm_stats(norm):
        norm(torch.randn(4, 2, 8, 8) + 5)
    assert norm.running_mean.abs().sum() == 0 and norm.momentum == 0.1
