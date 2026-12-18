"""Train the dilated 1-D FrameNet on GPU (PyTorch) and export schema-validated NumPy weights.

Uses canonical ``.annotation.json`` Manual recordings (75% train split) + CirCor training
split (1,000 recordings, subject-disjoint from the 862 CirCor unseen test recordings).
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

DILATIONS = (1, 2, 4, 8, 16, 32, 1, 2, 4, 8)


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
    """Balanced random crop sampler across Manual and CirCor recordings with SpecAugment."""

    def __init__(self, records: Sequence[Dict], seed: int, circor_share: float = 0.35):
        self.rng = np.random.default_rng(seed)
        manual = [r for r in records if r["source"] == "manual" and len(r["labelled_at"]) > 0]
        circor = [r for r in records if r["source"] == "circor" and len(r["labelled_at"]) > 0]
        m_w = np.asarray([len(r["labelled_at"]) for r in manual], dtype=np.float64)
        c_w = np.asarray([len(r["labelled_at"]) for r in circor], dtype=np.float64)

        if len(manual) and len(circor):
            self.records = manual + circor
            self.probs = np.concatenate([
                (1.0 - circor_share) * (m_w / m_w.sum()),
                circor_share * (c_w / c_w.sum()),
            ])
        elif len(manual):
            self.records = manual
            self.probs = m_w / m_w.sum()
        else:
            self.records = circor
            self.probs = c_w / c_w.sum()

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
    circor_share: float = 0.35,
) -> FrameNet:
    torch.manual_seed(seed)
    n_in = records[0]["x"].shape[1]
    net = FrameNet(n_in, width=width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.1)
    class_weight = torch.tensor([1.0, 2.0, 2.0], device=device)
    sampler = _CropSampler(records, seed, circor_share=circor_share)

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
    ap.add_argument("--circor-share", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--output", type=Path, default=FRAME_MODEL_PATH)
    ap.add_argument("--work", type=Path, default=CACHE_DIR)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    print(f"Preparing signal cache (device={device})...", flush=True)
    train_meta, held_meta = prepare_training_cache(cache_dir=args.work, include_circor=True, jobs=args.jobs)
    train_recs = _load_arrays(train_meta)
    held_recs = _load_arrays(held_meta)
    print(
        f"Loaded {len(train_recs)} train ({sum(r['source']=='manual' for r in train_recs)} manual, "
        f"{sum(r['source']=='circor' for r in train_recs)} circor) + {len(held_recs)} held-out manual "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # Separate balanced group folds for manual and circor so every fold covers both sources cleanly
    m_folds = assign_balanced_group_folds([r for r in train_recs if r["source"] == "manual"], args.folds)
    c_folds = assign_balanced_group_folds([r for r in train_recs if r["source"] == "circor"], args.folds)
    fold_of = {**m_folds, **c_folds}

    oof: Dict[str, np.ndarray] = {}
    fold_reports = []
    for k in range(args.folds):
        tf = time.perf_counter()
        tr = [r for r in train_recs if fold_of[r["group"]] != k]
        va = [r for r in train_recs if fold_of[r["group"]] == k]
        net = train_one(tr, args.steps, args.seed + k, device, width=args.width, circor_share=args.circor_share)
        va_probs = [predict_torch(net, r["x"], device) for r in va]
        for r, p in zip(va, va_probs):
            oof[r["key"]] = p
        m_va = [(r, p) for r, p in zip(va, va_probs) if r["source"] == "manual"]
        c_va = [(r, p) for r, p in zip(va, va_probs) if r["source"] == "circor"]
        mf1 = _quick_s1_f1([r for r, _ in m_va], [p for _, p in m_va]) if m_va else 0.0
        cf1 = _quick_s1_f1([r for r, _ in c_va], [p for _, p in c_va]) if c_va else 0.0
        fold_reports.append({"fold": k, "manual_f1_60ms": round(mf1, 3), "circor_f1_60ms": round(cf1, 3), "sec": round(time.perf_counter() - tf, 1)})
        print(f"  fold {k}: manual S1 F1@60ms={mf1:.2f}%  circor S1 F1@60ms={cf1:.2f}%  ({time.perf_counter() - tf:.1f}s)", flush=True)

    # Train final model on all training recordings
    tf = time.perf_counter()
    final_net = train_one(train_recs, args.steps, args.seed + 100, device, width=args.width, circor_share=args.circor_share)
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
        "circor_share": args.circor_share,
        "folds": fold_reports,
        "held_out_manual_f1_60ms": round(held_f1, 3),
        "total_sec": round(time.perf_counter() - t0, 1),
    }
    (args.work / "frame_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved OOF -> {oof_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
