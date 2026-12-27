"""Unified benchmark suite for the remade engine: Manual (all + held-out), CirCor unseen, PhysioNet 2016, PASCAL A+B,
EPHNOGRAM, SensSmartTech.

Usage:
    python -m benchmarking.run_benchmark [--jobs 10] [--output PATH] [--baseline PATH]
        [--final-test]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from benchmarking import ephnogram, senssmarttech  # noqa: E402
from benchmarking.curve import compare_curves, summarize  # noqa: E402
from benchmarking.datasets import (  # noqa: E402
    CIRCOR_TRAINING,
    EPHNOGRAM_ROOT,
    MANUAL_ROOT,
    PASCAL_ROOT,
    PHYSIONET_2016,
    SENSSMARTTECH_ROOT,
)
from benchmarking.scoring import (  # noqa: E402
    DEFAULT_TOLERANCES_SEC,
    PHYSIONET_TEST_SETS,
    beats_by_rate,
    bpm_errors,
    derive_metrics,
    filter_to_windows,
    labeled_windows,
    load_circor_tsv,
    load_pascal_tasks,
    load_physionet2016_mat,
    physionet2016_recordings,
    s1_centers,
    s2_centers,
    score_file,
    split_circor_recordings,
    swapped_windows,
)
from benchmarking.split import (  # noqa: E402
    held_out_annotations,
    is_excluded,
    manual_pairs,
    unseen_source_annotations,
)
from pcg import annotation, audio  # noqa: E402
from pcg.engine import AudioSignal, EngineConfig, run_analysis  # noqa: E402
from pcg.engine.defects import KIND_PLAUSIBILITY  # noqa: E402

BPM_TOLERANCE = 5.0
POOR_F1 = 0.8
RATE_LIMITS = (100, 130, 160)

_CFG: Optional[EngineConfig] = None


def _init_worker(cfg_dict: Dict[str, Any]) -> None:
    global _CFG
    _CFG = EngineConfig.from_dict(cfg_dict)
    logging.getLogger().setLevel(logging.ERROR)


def _failed_counts(gt: Dict[str, List[float]]) -> Dict[str, Any]:
    """Score an analysis that produced nothing: every reference beat is missed."""
    return {
        **{k: {str(t): v for t, v in score_file(ref, [], [], DEFAULT_TOLERANCES_SEC).items()} for k, ref in gt.items()},
        "flagged": True,
        "bpm_errors": bpm_errors(gt["s1"], []),
        "swapped": swapped_windows(gt["s1"], [], []),
    }


def _eval_manual_one(task: Tuple[str, str, bool, bool]) -> Optional[Dict[str, Any]]:
    wav_s, ann_s, is_held_out, is_unseen_source = task
    wav_path, ann_path = Path(wav_s), Path(ann_s)
    ann = annotation.load(ann_path)
    derived = annotation.derived_states(ann.spans, ann.cuts)
    if not derived:
        return None
    gt_s1 = [s.center for s in ann.spans if s.kind == annotation.S1]
    gt_s2 = [s.center for s in ann.spans if s.kind == annotation.S2]
    scored_windows = [(s - 0.05, e + 0.05) for s, e, st in derived if st != "noisy"]
    curve_windows = labeled_windows([x for x in derived if x[2] != "noisy"])

    cfg = _CFG or EngineConfig()
    sig = audio.load_signal(wav_path)
    res = run_analysis(sig, cfg, cuts=ann.cuts)
    if not res.ok or res.timeline is None:
        return {
            "file": wav_path.name, "held_out": is_held_out, "unseen_source": is_unseen_source, "failed": True,
            "defects": {}, **_failed_counts({"s1": gt_s1, "s2": gt_s2}),
            "curve": compare_curves(gt_s1, curve_windows, sig.duration_sec, res.metrics, cfg),
        }

    p_s1 = filter_to_windows(res.timeline.sound_centers_sec("S1").tolist(), scored_windows)
    p_s2 = filter_to_windows(res.timeline.sound_centers_sec("S2").tolist(), scored_windows)
    s1_c = score_file(gt_s1, p_s1, p_s2, DEFAULT_TOLERANCES_SEC)
    s2_c = score_file(gt_s2, p_s2, p_s1, DEFAULT_TOLERANCES_SEC)

    defects: Dict[str, int] = {}
    for d in res.defects:
        defects[d.kind] = defects.get(d.kind, 0) + 1

    return {
        "file": wav_path.name,
        "held_out": is_held_out,
        "unseen_source": is_unseen_source,
        "failed": False,
        "s1": {str(k): v for k, v in s1_c.items()},
        "s2": {str(k): v for k, v in s2_c.items()},
        "flagged": res.quality.failed,
        "bpm_errors": bpm_errors(gt_s1, p_s1),
        "swapped": swapped_windows(gt_s1, p_s1, p_s2),
        "curve": compare_curves(gt_s1, curve_windows, sig.duration_sec, res.metrics, cfg),
        "defects": defects,
    }


def _eval_states_one(task: Tuple[str, str, str]) -> Optional[Dict[str, Any]]:
    """A recording with labelled S1 and S2 states: CirCor (.tsv) or PhysioNet 2016 (.mat)."""
    group, wav_s, labels_s = task
    gt_spans = load_physionet2016_mat(labels_s) if labels_s.endswith(".mat") else load_circor_tsv(labels_s)
    gt_s1, gt_s2 = s1_centers(gt_spans), s2_centers(gt_spans)
    if not gt_s1:
        return None
    windows = labeled_windows(gt_spans)
    cfg = _CFG or EngineConfig()
    res = run_analysis(audio.load_signal(wav_s), cfg)
    curve = compare_curves(gt_s1, windows, res.duration_sec, res.metrics, cfg)
    if not res.ok or res.timeline is None:
        return {"file": os.path.basename(wav_s), "group": group, "failed": True, "curve": curve,
                **_failed_counts({"s1": gt_s1, "s2": gt_s2})}
    p_s1 = filter_to_windows(res.timeline.sound_centers_sec("S1").tolist(), windows)
    p_s2 = filter_to_windows(res.timeline.sound_centers_sec("S2").tolist(), windows)
    return {
        "file": os.path.basename(wav_s),
        "group": group,
        "failed": False,
        "s1": {str(k): v for k, v in score_file(gt_s1, p_s1, p_s2, DEFAULT_TOLERANCES_SEC).items()},
        "s2": {str(k): v for k, v in score_file(gt_s2, p_s2, p_s1, DEFAULT_TOLERANCES_SEC).items()},
        "curve": curve,
        "flagged": res.quality.failed,
        "bpm_errors": bpm_errors(gt_s1, p_s1),
        "swapped": swapped_windows(gt_s1, p_s1, p_s2),
    }


def _eval_pascal_one(task: Tuple[str, str, List[float]]) -> Optional[Dict[str, Any]]:
    group, wav_s, gt_s1 = task
    cfg = _CFG or EngineConfig()
    res = run_analysis(audio.load_signal(wav_s), cfg)
    curve = compare_curves(gt_s1, [(min(gt_s1), max(gt_s1))] if gt_s1 else [], res.duration_sec, res.metrics, cfg)
    if not res.ok or res.timeline is None:
        return {"file": os.path.basename(wav_s), "group": group, "failed": True, "curve": curve,
                **_failed_counts({"s1": gt_s1})}
    p_s1 = res.timeline.sound_centers_sec("S1").tolist()
    p_s2 = res.timeline.sound_centers_sec("S2").tolist()
    return {
        "file": os.path.basename(wav_s),
        "group": group,
        "failed": False,
        "curve": curve,
        "s1": {str(k): v for k, v in score_file(gt_s1, p_s1, p_s2, DEFAULT_TOLERANCES_SEC).items()},
        "flagged": res.quality.failed,
        "bpm_errors": bpm_errors(gt_s1, p_s1),
        "swapped": swapped_windows(gt_s1, p_s1, p_s2),
    }


def _eval_ephnogram_one(task: Tuple[ephnogram.Record]) -> Optional[Dict[str, Any]]:
    record = task[0]
    ecg, sig = ephnogram.read_record(record.header)
    info = {"file": record.name, "subject": record.subject, "activity": record.activity}
    return _eval_against_ecg(info, ephnogram.ecg_reference(ecg), sig, ephnogram.S1_DELAY_SEC)


def _eval_senssmarttech_one(task: Tuple[senssmarttech.Record]) -> Optional[Dict[str, Any]]:
    ref, sig = senssmarttech.read_record(task[0])
    info = {"file": task[0].name, "subject": task[0].subject}
    return _eval_against_ecg(info, ref, sig, senssmarttech.S1_DELAY_SEC)


def _eval_against_ecg(
    info: Dict[str, Any], ref: ephnogram.EcgReference, sig: AudioSignal, s1_delay_sec: float,
) -> Optional[Dict[str, Any]]:
    if not len(ref.r_peaks):
        return None
    s1 = ref.r_peaks + s1_delay_sec
    s1 = s1[s1 < sig.duration_sec]  # the sound of a last heartbeat can come after the recording stops
    gt_s1 = s1.tolist()
    tol = max(DEFAULT_TOLERANCES_SEC)
    windows = [(a + s1_delay_sec - tol, min(b + s1_delay_sec, gt_s1[-1]) + tol) for a, b in ref.windows]
    info["scored_sec"] = sum(b - a for a, b in ref.windows)
    cfg = _CFG or EngineConfig()
    res = run_analysis(sig, cfg)
    info["curve"] = compare_curves(gt_s1, windows, sig.duration_sec, res.metrics, cfg)
    if not res.ok or res.timeline is None:
        return {**info, "failed": True, **_failed_counts({"s1": gt_s1}),
                "by_rate": beats_by_rate(gt_s1, [], [], RATE_LIMITS)}
    p_s1 = filter_to_windows(res.timeline.sound_centers_sec("S1").tolist(), windows)
    p_s2 = filter_to_windows(res.timeline.sound_centers_sec("S2").tolist(), windows)
    return {
        **info,
        "failed": False,
        "s1": {str(k): v for k, v in score_file(gt_s1, p_s1, p_s2, DEFAULT_TOLERANCES_SEC).items()},
        "flagged": res.quality.failed,
        "bpm_errors": bpm_errors(gt_s1, p_s1),
        "swapped": swapped_windows(gt_s1, p_s1, p_s2),
        "by_rate": beats_by_rate(gt_s1, p_s1, p_s2, RATE_LIMITS),
    }


def _ecg_cohort(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_rate: Dict[str, Dict[str, int]] = {}
    for r in rows:
        for band, counts in r["by_rate"].items():
            total = by_rate.setdefault(band, dict.fromkeys(counts, 0))
            for k, v in counts.items():
                total[k] += v
    return {
        **_cohort(rows, "s1"),
        "people": len({r["subject"] for r in rows}),
        "scored_hours": round(sum(r["scored_sec"] for r in rows) / 3600.0, 2),
        "by_rate": by_rate,
        "per_file": {
            r["file"]: {**({"activity": r["activity"]} if "activity" in r else {}), "f1": round(100.0 * derive_metrics(r["s1"]["0.1"])["f1"], 2),
                        "swapped_windows": r["swapped"][0], "windows": r["swapped"][1], "flagged": r["flagged"]}
            for r in rows
        },
    }


def _pool(rows: List[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
    """Pooled counts and scores, plus the per-file mean F1 that long recordings cannot dominate."""
    out: Dict[str, Dict[str, Any]] = {}
    for tol in ("0.06", "0.1"):
        tot = {"tp": 0, "fn": 0, "fp": 0, "flip": 0}
        per_file = []
        for r in rows:
            for k in tot:
                tot[k] += r[key][tol][k]
            per_file.append(derive_metrics(r[key][tol])["f1"])
        m = {k: round(v * 100, 3) for k, v in derive_metrics(tot).items()}
        out[tol] = {
            **tot, **m,
            "mean_file_f1": round(100.0 * sum(per_file) / len(per_file), 3) if per_file else 0.0,
            "worst_file_f1": round(100.0 * min(per_file), 3) if per_file else 0.0,
        }
    return out


def _bpm_accuracy(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Heart-rate error over 10-second windows, pooled and averaged per recording."""
    per_file = [r["bpm_errors"] for r in rows if r["bpm_errors"]]
    pooled = sorted(e for errors in per_file for e in errors)
    if not pooled:
        return {"windows": 0}

    def within(errors: List[float]) -> float:
        return 100.0 * sum(e <= BPM_TOLERANCE for e in errors) / len(errors)

    median = pooled[len(pooled) // 2]
    return {
        "windows": len(pooled),
        "median_error": round(median, 3) if median != float("inf") else None,
        "within_5bpm_pct": round(within(pooled), 3),
        "mean_file_within_5bpm_pct": round(sum(map(within, per_file)) / len(per_file), 3),
    }


def _warnings(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    """How often the plausibility gate warns, and whether it warns about the badly labelled recordings."""
    poor = [r for r in rows if derive_metrics(r["s1"]["0.1"])["f1"] < POOR_F1]
    return {
        "flagged": sum(r["flagged"] for r in rows),
        "poor_s1": len(poor),
        "poor_s1_flagged": sum(r["flagged"] for r in poor),
    }


def _swaps(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Ten-second windows labelled the wrong way round, and the recordings they are in."""
    swapped, total = (sum(r["swapped"][i] for r in rows) for i in (0, 1))
    return {
        "windows": total,
        "swapped": swapped,
        "swapped_pct": round(100.0 * swapped / total, 3) if total else 0.0,
        "files_affected": sum(r["swapped"][0] > 0 for r in rows),
    }


def _cohort(rows: List[Dict[str, Any]], *keys: str) -> Dict[str, Any]:
    return {
        "files": len(rows),
        "failed": sum(1 for r in rows if r["failed"]),
        "bpm": _bpm_accuracy(rows),
        "warnings": _warnings(rows),
        "swaps": _swaps(rows),
        "curve": summarize(rows),
        **{k: _pool(rows, k) for k in keys},
    }


def _run_pool(fn, tasks: List[Tuple], jobs: int, cfg_dict: Dict[str, Any], chunksize: int = 1) -> List[Dict[str, Any]]:
    with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(cfg_dict,)) as ex:
        return [r for r in ex.map(fn, tasks, chunksize=chunksize) if r is not None]


COHORT_TITLES = {
    "manual": "Manual, all (includes training files)",
    "manual_held_out": "Manual, held out",
    "manual_unseen_source": "Manual, held out, unseen source",
    "circor_unseen": "CirCor, unseen patients",
    "physionet_2016": "PhysioNet 2016, unseen hospitals",
    "pascal": "PASCAL A+B",
    "ephnogram_dev": "EPHNOGRAM, development (in training)",
    "ephnogram_test": "EPHNOGRAM, final test",
    "senssmarttech_dev": "SensSmartTech, development",
    "senssmarttech_test": "SensSmartTech, final test",
}
ECG_COHORTS = ("ephnogram_dev", "ephnogram_test", "senssmarttech_dev", "senssmarttech_test")


def print_table(results: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> None:
    print("\n=== Benchmark Results ===")
    print(f"  {'':44s}{'files':>6s}{'pooled F1':>11s}{'file mean':>11s}{'worst':>8s}")
    for cohort, title in COHORT_TITLES.items():
        if cohort not in results:
            continue
        for sound in ("s1", "s2"):
            # The manual S2 labels were never checked by hand, so they are saved but not shown.
            if sound not in results[cohort] or (sound == "s2" and cohort.startswith("manual")):
                continue
            for tol, label in (("0.1", "@100ms"), ("0.06", "@60ms")):
                m = results[cohort][sound][tol]
                ref = ((base or {}).get(cohort) or {}).get(sound, {}).get(tol, {}).get("f1")
                delta = f"   {m['f1'] - ref:+.3f} vs baseline" if ref is not None else ""
                print(f"  {f'{title} {sound.upper()} {label}':44s}{results[cohort]['files']:6d}"
                      f"{m['f1']:11.3f}{m['mean_file_f1']:11.3f}{m['worst_file_f1']:8.1f}{delta}")
    print(f"\n  {'Heart rate (10 s windows)':44s}{'windows':>9s}{'median err':>12s}{'within 5':>10s}{'file mean':>11s}")
    for cohort, title in COHORT_TITLES.items():
        m = (results.get(cohort) or {}).get("bpm") or {}
        if m.get("windows"):
            median = "none" if m["median_error"] is None else f"{m['median_error']:.2f}"
            print(f"  {title:44s}{m['windows']:9d}{median:>12s}"
                  f"{m['within_5bpm_pct']:9.1f}%{m['mean_file_within_5bpm_pct']:10.1f}%")
    for part, heading in (("all", "BPM curve against the true curve"), ("solid", "The same, solid part only")):
        print(f"\n  {heading:44s}{'files':>9s}{'shown':>9s}{'median file':>13s}{'file mean':>11s}{'all time':>10s}"
              f"{'within 5':>10s}{'max off':>9s}")
        for cohort, title in COHORT_TITLES.items():
            curve = (results.get(cohort) or {}).get("curve") or {}
            m = curve.get(part) or {}
            if m.get("mean_error") is not None:
                print(f"  {title:44s}{curve['files']:9d}{m['shown_pct']:8.1f}%{m['median_error']:13.2f}{m['mean_error']:11.2f}"
                      f"{m['pooled_mean_error']:10.2f}{m['pooled_within_5bpm_pct']:9.1f}%{m['max_off_pct']:8.1f}%")
    print(f"\n  {'S1/S2 swaps (10 s windows)':44s}{'windows':>9s}{'swapped':>12s}{'files':>10s}")
    for cohort, title in COHORT_TITLES.items():
        if cohort in results:
            m = results[cohort]["swaps"]
            print(f"  {title:44s}{m['windows']:9d}{m['swapped_pct']:11.2f}%{m['files_affected']:10d}")
    for cohort in ECG_COHORTS:
        if cohort in results:
            print(f"\n  {COHORT_TITLES[cohort] + ' S1 by heart rate':44s}{'beats':>9s}{'found':>12s}{'swapped':>10s}")
            for band, m in results[cohort]["by_rate"].items():
                n = max(1, m["beats"])
                print(f"  {band + ' BPM':44s}{m['beats']:9d}{100 * m['found'] / n:11.2f}%{100 * m['swapped'] / n:9.2f}%")
    if "physionet_2016" in results:
        print(f"\n  {'PhysioNet 2016 by set, F1 @100ms':44s}{'S1':>9s}{'S2':>12s}")
        for name, m in results["physionet_2016"]["by_set"].items():
            print(f"  {'Set ' + name.upper():44s}{m['s1']:9.2f}{m['s2']:12.2f}")
    print(f"\n  {'Recordings with S1 F1 below 80%':44s}{'files':>9s}{'warned':>12s}")
    for cohort, title in COHORT_TITLES.items():
        if cohort in results:
            m = results[cohort]["warnings"]
            print(f"  {title:44s}{m['poor_s1']:9d}{m['poor_s1_flagged']:12d}")
    failed = {k: v["failed"] for k, v in results.items() if isinstance(v, dict) and v.get("failed")}
    defects = dict(results["manual"]["defects"])
    flagged = defects.pop(KIND_PLAUSIBILITY, 0)
    print(f"  Structural defects (manual): {defects or 'none'}")
    print(f"  Recordings flagged by the BPM plausibility gate (manual): {flagged}")
    print(f"  Failed analyses (scored as all missed): {failed or 'none'}")


def run_suite(
    cfg: EngineConfig,
    *,
    jobs: int = 10,
    include_circor: bool = True,
    include_physionet: bool = True,
    include_pascal: bool = True,
    include_ephnogram: bool = True,
    include_senssmarttech: bool = True,
    final_test: bool = False,
    baseline_path: Optional[Path] = None,
) -> Dict[str, Any]:
    cfg_dict = cfg.to_dict()
    results: Dict[str, Any] = {}

    every = manual_pairs(MANUAL_ROOT)
    held_out, unseen = held_out_annotations(every), unseen_source_annotations(every)
    # Longest first, so one long recording is not left running alone at the end.
    pairs = sorted((p for p in every if not is_excluded(p[1])), key=lambda p: -p[0].stat().st_size)
    rows = _run_pool(_eval_manual_one, [(str(w), str(a), a in held_out, a in unseen) for w, a in pairs], jobs, cfg_dict)
    defects: Dict[str, int] = {}
    for r in rows:
        for kind, n in r["defects"].items():
            defects[kind] = defects.get(kind, 0) + n
    results["manual"] = {**_cohort(rows, "s1", "s2"), "defects": defects}
    results["manual_held_out"] = _cohort([r for r in rows if r["held_out"]], "s1", "s2")
    results["manual_unseen_source"] = _cohort([r for r in rows if r["unseen_source"]], "s1", "s2")

    if include_circor and CIRCOR_TRAINING.is_dir():
        _, test_pairs = split_circor_recordings(CIRCOR_TRAINING)
        rows = _run_pool(_eval_states_one, [("circor", str(w), str(t)) for w, t in test_pairs], jobs, cfg_dict, 4)
        results["circor_unseen"] = _cohort(rows, "s1", "s2")

    if include_physionet and PHYSIONET_2016.is_dir():
        tasks = [(g, str(w), str(m)) for g, w, m in physionet2016_recordings(PHYSIONET_2016, PHYSIONET_TEST_SETS)]
        rows = _run_pool(_eval_states_one, tasks, jobs, cfg_dict, 4)
        results["physionet_2016"] = {
            **_cohort(rows, "s1", "s2"),
            "by_set": {
                g: {**{k: _pool([r for r in rows if r["group"] == g], k)["0.1"]["f1"] for k in ("s1", "s2")},
                    "curve_error": (summarize([r for r in rows if r["group"] == g]).get("all") or {}).get("pooled_mean_error")}
                for g in sorted({r["group"] for r in rows})
            },
        }

    if include_pascal and PASCAL_ROOT.is_dir():
        rows = _run_pool(_eval_pascal_one, [(g, str(p), s1) for g, p, s1 in load_pascal_tasks(PASCAL_ROOT)], jobs, cfg_dict, 4)
        results["pascal"] = _cohort(rows, "s1")

    if include_ephnogram and EPHNOGRAM_ROOT.is_dir():
        for side, cohort in (("development", "ephnogram_dev"), ("test", "ephnogram_test")):
            if side == "test" and not final_test:
                continue
            tasks = [(r,) for r in ephnogram.cohort_records(EPHNOGRAM_ROOT, side)]
            tasks.sort(key=lambda t: -t[0].header.with_suffix(".dat").stat().st_size)
            results[cohort] = _ecg_cohort(_run_pool(_eval_ephnogram_one, tasks, jobs, cfg_dict))

    if include_senssmarttech and SENSSMARTTECH_ROOT.is_dir():
        for side, cohort in (("development", "senssmarttech_dev"), ("test", "senssmarttech_test")):
            if side == "test" and not final_test:
                continue
            tasks = [(r,) for r in senssmarttech.cohort_records(SENSSMARTTECH_ROOT, side)]
            results[cohort] = _ecg_cohort(_run_pool(_eval_senssmarttech_one, tasks, jobs, cfg_dict, 2))

    base = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path is not None else None
    print_table(results, base)
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark the remade PCG engine.")
    ap.add_argument("--jobs", "-j", type=int, default=min(12, max(1, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--no-circor", action="store_true")
    ap.add_argument("--no-physionet", action="store_true")
    ap.add_argument("--no-pascal", action="store_true")
    ap.add_argument("--no-ephnogram", action="store_true")
    ap.add_argument("--no-senssmarttech", action="store_true")
    ap.add_argument("--final-test", action="store_true",
                    help="also score the EPHNOGRAM and SensSmartTech test people; use it to confirm a finished change, not to tune")
    ap.add_argument("--baseline", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    res = run_suite(
        EngineConfig(),
        jobs=args.jobs,
        include_circor=not args.no_circor,
        include_physionet=not args.no_physionet,
        include_pascal=not args.no_pascal,
        include_ephnogram=not args.no_ephnogram,
        include_senssmarttech=not args.no_senssmarttech,
        final_test=args.final_test,
        baseline_path=args.baseline,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
