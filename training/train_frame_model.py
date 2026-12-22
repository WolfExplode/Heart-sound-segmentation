"""Train the dilated 1-D FrameNet on GPU (PyTorch) and export schema-validated NumPy weights.

Uses canonical ``.annotation.json`` Manual recordings (75% train split) + CirCor training
split (1,000 recordings, patient-disjoint from the CirCor unseen test recordings) + the EPHNOGRAM
development people (labels from their ECG).
Produces:
  - ``pcg/engine/models/frame_model.npz`` (final model trained on all training folds)
  - ``outputs/train_cache/frame_oof.npz`` (4-fold source/subject-grouped OOF predictions)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch import nn

from pcg.engine.config import DEFAULT_CONFIG
from pcg.engine.models import CLASSES, FRAME_MODEL_PATH, predict_frames
from pcg.engine.models.bundle import FRAME_SCHEMA_VERSION, validate_frame_weights
from pcg.engine.proposals import frame_s1_peak_frames
from training.datasets import (
    CACHE_DIR,
    IGNORE,
    assign_balanced_group_folds,
    prepare_training_cache,
)

# Sees about 1.6 s to each side, so a beat hidden by noise can be read from its neighbours.
DILATIONS = (1, 2, 4, 8, 16, 32, 64, 1, 2, 4, 8, 16)
# Share of the training crops drawn from each source.
SOURCE_SHARES = {"manual": 0.45, "circor": 0.25, "ephnogram": 0.30}


class FrameNet(nn.Module):
    """Dilated residual 1-D ConvNet over 100 Hz log-power spectrograms."""

    def __init__(self, n_in: int, width: int = 48, dilations: Sequence[int] = DILATIONS, dropout: float = 0.1):
        super().__init__()
        self.dilations = tuple(dilations)
        self.inp = nn.Conv1d(n_in, width, 5, padding=2)
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in self.dilations)
        self.projs = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in self.dilations)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Conv1d(width, len(CLASSES), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, F, T)
        x = torch.relu(self.inp(x))
        for conv, proj in zip(self.blocks, self.projs):
            x = x + proj(self.drop(torch.relu(conv(x))))
        return self.out(x)

    def export_weights(self) -> Dict[str, np.ndarray]:
        def _arr(t: torch.Tensor) -> np.ndarray:
            return t.detach().cpu().numpy().astype(np.float32)

        sig_cfg = DEFAULT_CONFIG.signal
        w: Dict[str, np.ndarray] = {
            "schema_version": np.int32(FRAME_SCHEMA_VERSION),
            "frame_rate": np.int32(sig_cfg.frame_rate),
            "band_hz": np.asarray([sig_cfg.spectrogram_low_hz, sig_cfg.spectrogram_high_hz], dtype=np.float32),
            "in_w": _arr(self.inp.weight),
            "in_b": _arr(self.inp.bias),
            "out_w": _arr(self.out.weight),
            "out_b": _arr(self.out.bias),
            "dilations": np.asarray(self.dilations, dtype=np.int32),
        }
        for i, (conv, proj) in enumerate(zip(self.blocks, self.projs)):
            w[f"b{i}_w"], w[f"b{i}_b"] = _arr(conv.weight), _arr(conv.bias)
            w[f"b{i}_p"], w[f"b{i}_pb"] = _arr(proj.weight), _arr(proj.bias)
        return validate_frame_weights(w)


class _CropSampler:
    """Random crops with SpecAugment. Each source gets a fixed share, spread over its labelled time."""

    def __init__(self, records: Sequence[Dict], seed: int, shares: Dict[str, float]):
        self.rng = np.random.default_rng(seed)
        self.records, weights = [], []
        for source, share in shares.items():
            rows = [r for r in records if r["source"] == source and len(r["labelled_at"]) > 0]
            if rows and share > 0:
                w = np.asarray([len(r["labelled_at"]) for r in rows], dtype=np.float64)
                self.records.extend(rows)
                weights.append(share * w / w.sum())
        self.probs = np.concatenate(weights)
        self.probs /= self.probs.sum()

    def fill(self, xb: np.ndarray, yb: np.ndarray) -> None:
        rng, n_in, crop = self.rng, xb.shape[1], xb.shape[2]
        picks = rng.choice(len(self.records), size=len(xb), p=self.probs)
        for b, idx in enumerate(picks):
            rec = self.records[int(idx)]
            anchor = int(rng.choice(rec["labelled_at"]))
            start = int(np.clip(anchor - int(rng.integers(crop)), 0, max(0, len(rec["y"]) - crop)))
            sx = rec["x"][start : start + crop].T
            sy = rec["y"][start : start + crop]
            xb[b, :, : sx.shape[1]] = sx
            yb[b, : len(sy)] = sy
            # Spectral tilt/offset + frequency/time masking
            xb[b] += (rng.normal(0.0, 0.3) * np.linspace(-1.0, 1.0, n_in) + rng.normal(0.0, 0.2, n_in))[:, None]
            f0 = int(rng.integers(n_in))
            xb[b, f0 : f0 + int(rng.integers(0, 4))] = 0.0
            if rng.random() < 0.3:
                t0 = int(rng.integers(crop))
                xb[b, :, t0 : t0 + int(rng.integers(5, 25))] = 0.0


def _load_arrays(meta: Sequence[Dict]) -> List[Dict]:
    loaded = []
    for m in meta:
        with np.load(m["npz"]) as d:
            x = d["spectrogram"].astype(np.float32)
            y = d["y_frames"].astype(np.int64)
            gt_s1 = d["gt_s1"].astype(np.float64)
            windows = d["windows"].astype(np.float64)
        loaded.append({
            **m,
            "x": x,
            "y": y,
            "labelled_at": np.flatnonzero(y != IGNORE),
            "gt_s1": gt_s1,
            "windows": windows,
        })
    return loaded


def train_one(
    records: Sequence[Dict],
    steps: int,
    seed: int,
    device: str,
    *,
    width: int = 48,
    crop: int = 1000,
    batch: int = 32,
    shares: Dict[str, float] = SOURCE_SHARES,
    dilations: Sequence[int] = DILATIONS,
) -> FrameNet:
    torch.manual_seed(seed)
    n_in = records[0]["x"].shape[1]
    net = FrameNet(n_in, width=width, dilations=dilations).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.1)
    class_weight = torch.tensor([1.0, 2.0, 2.0], device=device)
    sampler = _CropSampler(records, seed, shares)

    use_cuda = torch.device(device).type == "cuda"
    buffers = [
        (
            torch.empty((batch, n_in, crop), dtype=torch.float32, pin_memory=use_cuda),
            torch.empty((batch, crop), dtype=torch.int64, pin_memory=use_cuda),
        )
        for _ in range(2)
    ]
    events = [None, None]
    net.train()
    for step in range(steps):
        slot = step % 2
        xb, yb = buffers[slot]
        if events[slot] is not None:
            events[slot].synchronize()
        x_np, y_np = xb.numpy(), yb.numpy()
        x_np.fill(0.0)
        y_np.fill(IGNORE)
        sampler.fill(x_np, y_np)
        xg, yg = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        if use_cuda:
            events[slot] = torch.cuda.Event()
            events[slot].record()
        loss = nn.functional.cross_entropy(net(xg), yg, weight=class_weight, ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    return net


def predict_torch(net: FrameNet, x: np.ndarray, device: str) -> np.ndarray:
    with torch.no_grad():
        logits = net(torch.from_numpy(x.T[None]).to(device))[0].T
        return torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32)


def _quick_s1_f1(records: Sequence[Dict], probs_list: Sequence[np.ndarray], tol: float = 0.06) -> float:
    from benchmarking.scoring import derive_metrics, filter_to_windows, score_file

    tot = {"tp": 0, "fn": 0, "fp": 0, "flip": 0}
    fr = float(DEFAULT_CONFIG.signal.frame_rate)
    for rec, p in zip(records, probs_list):
        peaks = frame_s1_peak_frames(p, 0.5) / fr
        kept = []
        for t in peaks:
            if not kept or t - kept[-1] >= 0.15:
                kept.append(float(t))
        wins = [tuple(w) for w in rec["windows"].tolist()]
        pred = filter_to_windows(kept, wins)
        c = score_file(rec["gt_s1"].tolist(), pred, [], (tol,))[tol]
        for k in tot:
            tot[k] += c[k]
    return derive_metrics(tot)["f1"] * 100.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Train FrameNet on GPU with OOF predictions.")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--output", type=Path, default=FRAME_MODEL_PATH)
    ap.add_argument("--work", type=Path, default=CACHE_DIR)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    print(f"Preparing signal cache (device={device})...", flush=True)
    train_meta, held_meta = prepare_training_cache(cache_dir=args.work, jobs=args.jobs)
    train_recs = _load_arrays(train_meta)
    held_recs = _load_arrays(held_meta)
    print(
        f"Loaded {len(train_recs)} train ({sum(r['source']=='manual' for r in train_recs)} manual, "
        f"{sum(r['source']=='circor' for r in train_recs)} circor, "
        f"{sum(r['source']=='ephnogram' for r in train_recs)} ephnogram) + {len(held_recs)} held-out manual "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # Balance the folds within each source, so every fold covers all of them
    fold_of: Dict[str, int] = {}
    for source in SOURCE_SHARES:
        fold_of.update(assign_balanced_group_folds([r for r in train_recs if r["source"] == source], args.folds))

    oof: Dict[str, np.ndarray] = {}
    fold_reports = []
    for k in range(args.folds):
        tf = time.perf_counter()
        tr = [r for r in train_recs if fold_of[r["group"]] != k]
        va = [r for r in train_recs if fold_of[r["group"]] == k]
        net = train_one(tr, args.steps, args.seed + k, device, width=args.width)
        va_probs = [predict_torch(net, r["x"], device) for r in va]
        for r, p in zip(va, va_probs):
            oof[r["key"]] = p
        scores = {}
        for source in SOURCE_SHARES:
            rows = [(r, p) for r, p in zip(va, va_probs) if r["source"] == source]
            if rows:
                scores[source] = round(_quick_s1_f1([r for r, _ in rows], [p for _, p in rows]), 3)
        sec = round(time.perf_counter() - tf, 1)
        fold_reports.append({"fold": k, "s1_f1_60ms": scores, "sec": sec})
        print(f"  fold {k}: S1 F1@60ms " + "  ".join(f"{n}={v:.2f}%" for n, v in scores.items()) + f"  ({sec}s)", flush=True)

    # Train final model on all training recordings
    tf = time.perf_counter()
    final_net = train_one(train_recs, args.steps, args.seed + 100, device, width=args.width)
    weights = final_net.export_weights()

    # Verify NumPy inference matches exact FP32 PyTorch CPU output (avoids Ampere TF32 rounding)
    sample_x = held_recs[0]["x"][:500]
    np.testing.assert_allclose(
        predict_torch(final_net.cpu(), sample_x, "cpu"),
        predict_frames(sample_x, weights),
        atol=1e-5,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **weights)

    held_probs = [predict_frames(r["x"], weights) for r in held_recs]
    held_f1 = _quick_s1_f1(held_recs, held_probs)
    print(f"  final ({time.perf_counter() - tf:.1f}s): held-out manual S1 F1@60ms={held_f1:.2f}% -> {args.output}", flush=True)

    # Save OOF archive keyed by record key
    keys = sorted(oof)
    oof_path = args.work / "frame_oof.npz"
    np.savez_compressed(oof_path, keys=np.asarray(keys, dtype="U"), **{f"p{i}": oof[k] for i, k in enumerate(keys)})

    report = {
        "device": device,
        "steps": args.steps,
        "width": args.width,
        "source_shares": SOURCE_SHARES,
        "dilations": DILATIONS,
        "folds": fold_reports,
        "held_out_manual_f1_60ms": round(held_f1, 3),
        "total_sec": round(time.perf_counter() - t0, 1),
    }
    (args.work / "frame_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved OOF -> {oof_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
