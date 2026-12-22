"""Train the 1-D U-Net FrameNet on GPU (PyTorch) and export schema-validated NumPy weights.

Uses canonical ``.annotation.json`` Manual recordings (75% train split) + CirCor training
split (1,000 recordings, patient-disjoint from the CirCor unseen test recordings) + the EPHNOGRAM
development people (labels from their ECG) + PhysioNet 2016 sets B, D and E.
Produces:
  - ``pcg/engine/models/frame_model.npz`` (the model, trained on all of them)
  - ``outputs/train_cache/frame_report.json`` (cross-validated scores: use these to choose between recipes)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from pcg.engine.config import DEFAULT_CONFIG
from pcg.engine.cycle_path import decode_cycles
from pcg.engine.models import FRAME_MODEL_PATH, STATES, predict_states, split_networks, state_probabilities
from pcg.engine.models.frame_cnn import DEPTH, FRAME_SCHEMA_VERSION, FRAMES_PER_STEP, STRIDE
from training.datasets import (
    CACHE_DIR,
    IGNORE,
    assign_balanced_group_folds,
    prepare_training_cache,
)

WIDTH = 32
CROP = 1024  # 10 ms frames per training crop
# Share of the training crops drawn from each source.
SOURCE_SHARES = {"manual": 0.25, "circor": 0.20, "ephnogram": 0.25, "physionet": 0.30}


def _block(n_in: int, n_out: int, dropout: float = 0.3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(n_in, n_out, 3, padding=1), nn.BatchNorm1d(n_out), nn.ReLU(), nn.Dropout(dropout),
        nn.Conv1d(n_out, n_out, 3, padding=1), nn.BatchNorm1d(n_out), nn.ReLU(),
    )


class FrameNet(nn.Module):
    """1-D U-Net over 100 Hz log-power spectrograms (after Renna et al. 2019 and Jang et al. 2024)."""

    def __init__(self, n_in: int, width: int = WIDTH):
        super().__init__()
        ch = [width * 2**i for i in range(DEPTH + 1)]
        self.down = nn.ModuleList(_block(a, b) for a, b in zip([n_in] + ch, ch))
        self.up = nn.ModuleList(_block(ch[i] + ch[i + 1], ch[i]) for i in range(DEPTH))
        self.out = nn.Conv1d(width, len(STATES), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, F, T), T a multiple of STRIDE
        x = nn.functional.avg_pool1d(x, FRAMES_PER_STEP)
        skips = []
        for level, block in enumerate(self.down):
            x = block(nn.functional.max_pool1d(x, 2) if level else x)
            skips.append(x)
        for level in reversed(range(DEPTH)):
            x = self.up[level](torch.cat([x.repeat_interleave(2, dim=2), skips[level]], dim=1))
        return nn.functional.interpolate(self.out(x), scale_factor=FRAMES_PER_STEP, mode="linear", align_corners=False)

    def export_weights(self) -> Dict[str, np.ndarray]:
        """NumPy weights with each batch norm merged into the convolution before it."""
        def _arr(t: torch.Tensor) -> np.ndarray:
            return t.detach().cpu().numpy().astype(np.float32)

        w: Dict[str, np.ndarray] = {"out_w": _arr(self.out.weight), "out_b": _arr(self.out.bias)}
        for kind, blocks in (("down", self.down), ("up", self.up)):
            for level, block in enumerate(blocks):
                for i, (conv, norm) in enumerate(((block[0], block[1]), (block[4], block[5]))):
                    gain = norm.weight / torch.sqrt(norm.running_var + norm.eps)
                    w[f"{kind}{level}_w{i}"] = _arr(conv.weight * gain[:, None, None])
                    w[f"{kind}{level}_b{i}"] = _arr((conv.bias - norm.running_mean) * gain + norm.bias)
        return w


def pack_networks(nets: Sequence[FrameNet]) -> Dict[str, np.ndarray]:
    """The arrays of a model file: each layer stacked over *nets*, in half precision."""
    sig_cfg = DEFAULT_CONFIG.signal
    layers = [net.export_weights() for net in nets]
    return {
        "schema_version": np.int32(FRAME_SCHEMA_VERSION),
        "frame_rate": np.int32(sig_cfg.frame_rate),
        "band_hz": np.asarray([sig_cfg.spectrogram_low_hz, sig_cfg.spectrogram_high_hz], dtype=np.float32),
        **{name: np.stack([w[name] for w in layers]).astype(np.float16) for name in layers[0]},
    }


class _CropSampler:
    """Random crops. Each source gets a fixed share, spread over its labelled time."""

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
        rng, crop = self.rng, xb.shape[2]
        picks = rng.choice(len(self.records), size=len(xb), p=self.probs)
        for b, idx in enumerate(picks):
            rec = self.records[int(idx)]
            anchor = int(rng.choice(rec["labelled_at"]))
            start = int(np.clip(anchor - int(rng.integers(crop)), 0, max(0, len(rec["y"]) - crop)))
            sx = rec["x"][start : start + crop].T
            sy = rec["y"][start : start + crop]
            xb[b, :, : sx.shape[1]] = sx
            yb[b, : len(sy)] = sy


def _augment(x: torch.Tensor, y: torch.Tensor, vary_sounds: bool) -> torch.Tensor:
    """Vary what differs between people, devices and chest positions. ``x``: ``(B, F, T)``, ``y``: ``(B, T)``.

    *vary_sounds* also changes the loudness of S1 and S2 and adds noise.
    """
    b, f, t = x.shape
    dev = x.device

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, device=dev)

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=dev)

    tilt = torch.linspace(-1.0, 1.0, f, device=dev)
    if vary_sounds:
        # Make S1 and S2 louder or quieter, each on its own, so that loudness does not tell them apart
        for state in ("S1", "S2"):
            inside = (y == STATES.index(state)).float()[:, None]
            soft = nn.functional.avg_pool1d(inside, 9, 1, 4, count_include_pad=False)
            x = x + soft * (normal(b) * 0.4 * (rand(b) < 0.7))[:, None, None]
        # Add background noise to half the crops, then normalize them again as the spectrogram is
        level = (rand(b) * 3.0 - 2.0)[:, None] + normal(b)[:, None] * 0.5 * tilt
        power = nn.functional.avg_pool1d(-torch.log(rand(b, f, t).clamp(min=1e-6)), 5, 1, 2)
        noisy = torch.logaddexp(x, level[..., None] + torch.log(power))
        centre = noisy.median(2, keepdim=True).values
        spread = 1.48 * (noisy - centre).abs().median(2, keepdim=True).values
        x = torch.where((rand(b) < 0.5)[:, None, None], (noisy - centre) / spread.clamp(min=0.5), x)
    # Tilt and offset the spectrum
    x = x + (normal(b)[:, None] * 0.3 * tilt + normal(b, f) * 0.2)[..., None]

    def band(n: int, start: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
        at = torch.arange(n, device=dev)
        return (at >= start[:, None]) & (at < (start + width)[:, None])

    # Hide up to three frequency bins and, in some crops, up to 0.24 s
    x = x.masked_fill(band(f, (rand(b) * f).long(), (rand(b) * 4).long())[..., None], 0.0)
    hidden = (5 + rand(b) * 20).long() * (rand(b) < 0.3)
    return x.masked_fill(band(t, (rand(b) * t).long(), hidden)[:, None], 0.0)


def _load_arrays(meta: Sequence[Dict]) -> List[Dict]:
    loaded = []
    for m in meta:
        with np.load(m["npz"]) as d:
            x = d["spectrogram"].astype(np.float32)
            y = d["y_frames"].astype(np.int64)
            gt_s1 = d["gt_s1"].astype(np.float64)
            gt_s2 = d["gt_s2"].astype(np.float64)
            windows = d["windows"].astype(np.float64)
        loaded.append({
            **m,
            "x": x,
            "y": y,
            "labelled_at": np.flatnonzero(y != IGNORE),
            "gt_s1": gt_s1,
            "gt_s2": gt_s2,
            "windows": windows,
        })
    return loaded


def train_one(
    records: Sequence[Dict],
    steps: int,
    seed: int,
    device: str,
    *,
    vary_sounds: bool = False,
    width: int = WIDTH,
    crop: int = CROP,
    batch: int = 48,
    shares: Dict[str, float] = SOURCE_SHARES,
) -> FrameNet:
    torch.manual_seed(seed)
    n_in = records[0]["x"].shape[1]
    net = FrameNet(n_in, width=width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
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
        augmented = _augment(xg, yg, vary_sounds)
        with torch.autocast("cuda", torch.bfloat16, enabled=use_cuda):
            logits = net(augmented)
        loss = nn.functional.cross_entropy(logits.float(), yg, ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    return net


def train_pair(records: Sequence[Dict], steps: int, seed: int, device: str, width: int) -> List[FrameNet]:
    """The model's two networks. The second copes better with new devices, the first with some adult recordings."""
    return [train_one(records, steps, seed, device, vary_sounds=vary, width=width) for vary in (False, True)]


def predict_torch(nets: Sequence[FrameNet], x: np.ndarray, device: str) -> np.ndarray:
    with torch.no_grad():
        padded = np.pad(x, ((0, -len(x) % STRIDE), (0, 0)))
        batch = torch.from_numpy(padded.T[None]).to(device)
        return sum(state_probabilities(net(batch)[0].T[: len(x)].cpu().numpy()) for net in nets) / len(nets)


def _beat_f1(records: Sequence[Dict], probs: Sequence[np.ndarray], tol: float = 0.1) -> Tuple[float, float]:
    """Pooled S1 and S2 F1 in percent, decoded as the engine does."""
    from benchmarking.scoring import derive_metrics, filter_to_windows, score_file

    totals = [{"tp": 0, "fn": 0, "fp": 0, "flip": 0} for _ in range(2)]
    frame_rate = DEFAULT_CONFIG.signal.frame_rate
    for rec, p in zip(records, probs):
        decoded = decode_cycles(np.log(np.maximum(p, 1e-12)), frame_rate, DEFAULT_CONFIG.decoder)
        windows = [tuple(w) for w in rec["windows"].tolist()]
        centers = decoded.reshape(-1, 2, 2).mean(axis=2).T  # S1, then S2
        for total, truth, frames in zip(totals, (rec["gt_s1"], rec["gt_s2"]), centers):
            found = filter_to_windows((frames[np.isfinite(frames)] / frame_rate).tolist(), windows)
            for k, v in score_file(truth.tolist(), found, [], (tol,))[tol].items():
                total[k] += v
    s1, s2 = (round(100.0 * derive_metrics(t)["f1"], 3) for t in totals)
    return s1, s2


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-validate FrameNet, then train it on every training recording.")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--width", type=int, default=WIDTH)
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
        f"{sum(r['source']=='ephnogram' for r in train_recs)} ephnogram, "
        f"{sum(r['source']=='physionet' for r in train_recs)} physionet) + {len(held_recs)} held-out manual "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # Balance the folds within each source, so every fold covers all of them
    fold_of: Dict[str, int] = {}
    for source in SOURCE_SHARES:
        fold_of.update(assign_balanced_group_folds([r for r in train_recs if r["source"] == source], args.folds))

    fold_reports = []
    for k in range(args.folds):
        tf = time.perf_counter()
        tr = [r for r in train_recs if fold_of[r["group"]] != k]
        va = [r for r in train_recs if fold_of[r["group"]] == k]
        nets = train_pair(tr, args.steps, args.seed + k, device, args.width)
        va_probs = [predict_torch(nets, r["x"], device) for r in va]
        scores = {}
        for source in SOURCE_SHARES:
            rows = [(r, p) for r, p in zip(va, va_probs) if r["source"] == source]
            if rows:
                scores[source] = _beat_f1([r for r, _ in rows], [p for _, p in rows])
        sec = round(time.perf_counter() - tf, 1)
        fold_reports.append({"fold": k, "s1_s2_f1_100ms": scores, "sec": sec})
        print(f"  fold {k}: S1/S2 F1 " + "  ".join(f"{n}={a:.2f}/{b:.2f}" for n, (a, b) in scores.items()) + f"  ({sec}s)", flush=True)

    # Train final model on all training recordings
    tf = time.perf_counter()
    final_nets = train_pair(train_recs, args.steps, args.seed + 100, device, args.width)
    arrays = pack_networks(final_nets)
    networks = split_networks(arrays)

    # Verify NumPy inference matches exact FP32 PyTorch CPU output (avoids Ampere TF32 rounding)
    sample_x = held_recs[0]["x"][:500]
    np.testing.assert_allclose(
        predict_torch([net.cpu() for net in final_nets], sample_x, "cpu"),
        predict_states(sample_x, networks),
        atol=5e-3,  # the file is in half precision
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)

    held_probs = [predict_states(r["x"], networks) for r in held_recs]
    held_s1, held_s2 = _beat_f1(held_recs, held_probs)
    print(f"  final ({time.perf_counter() - tf:.1f}s): held-out manual S1/S2 F1 {held_s1:.2f}/{held_s2:.2f} -> {args.output}", flush=True)

    report = {
        "device": device,
        "steps": args.steps,
        "width": args.width,
        "source_shares": SOURCE_SHARES,
        "folds": fold_reports,
        "held_out_manual_s1_s2_f1_100ms": (held_s1, held_s2),
        "total_sec": round(time.perf_counter() - t0, 1),
    }
    (args.work / "frame_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
