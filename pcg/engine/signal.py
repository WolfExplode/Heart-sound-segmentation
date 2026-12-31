"""Pure in-memory signal conditioning: envelopes, noise floor, HF noise spans, and spectrogram.

Accepts only an in-memory ``AudioSignal`` — zero disk I/O, zero subprocesses, zero
soundfile/pydub dependencies. Computes the 100 Hz log-power spectrogram once up front
so ``ConditionedSignal`` is completely immutable downstream.
"""
from __future__ import annotations

from bisect import bisect_left, insort
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
import logging
import math
import warnings
from typing import List, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import ifft, next_fast_len, rfft
from scipy.ndimage import rank_filter
from scipy.signal import (
    butter,
    filtfilt,
    find_peaks,
    firls,
    hilbert,
    iirnotch,
    peak_prominences,
    resample_poly,
    sosfiltfilt,
    welch,
)

try:
    import soxr as _soxr
except ImportError:  # pragma: no cover
    _soxr = None

from .config import SignalConfig
from .types import AudioSignal, ConditionedSignal, NoiseSegment

_MIN_PIECE_SEC = 0.1  # cuts closer together than this are one cut
_NO_NOISE_ENVELOPE = "High-frequency noise envelope failed; continuing without noise removal: %s"


def _hilbert_envelope(x: np.ndarray) -> np.ndarray:
    """Analytic-signal magnitude, zero-padded to an FFT-friendly length.

    Decoded lengths often have a large prime factor (e.g. 2*3*5*29*15473), which sends the
    exact-length FFT down a Bluestein path several times slower on hour-long recordings.
    """
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    x = np.asarray(x)
    if np.iscomplexobj(x):
        return np.abs(hilbert(x, N=next_fast_len(n))[:n]).astype(np.float64)
    # Same analytic signal as scipy.signal.hilbert, but the forward transform of the real
    # input is a real FFT (about half the work of the complex one hilbert runs).
    big = next_fast_len(n)
    half = rfft(x, big)
    half[1 : (big + 1) // 2] *= 2.0
    spec = np.zeros(big, dtype=half.dtype)
    spec[: len(half)] = half
    return np.abs(ifft(spec)[:n]).astype(np.float64)


def _resampled_length(n: int, orig_sr: int, target_sr: int) -> int:
    return n if orig_sr == target_sr else int(math.ceil(n * (float(target_sr) / float(orig_sr))))


def _resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality bandlimited resampling via libsoxr (SciPy polyphase fallback)."""
    if orig_sr == target_sr or samples.size == 0:
        return samples.copy()
    n_target = _resampled_length(samples.size, orig_sr, target_sr)
    if _soxr is not None:
        out = _soxr.resample(samples, orig_sr, target_sr, quality="HQ")
    else:
        g = math.gcd(int(target_sr), int(orig_sr))
        up, down = int(target_sr) // g, int(orig_sr) // g
        if max(up, down) > 2000:
            frac = Fraction(int(target_sr), int(orig_sr)).limit_denominator(500)
            up, down = frac.numerator, frac.denominator
        out = resample_poly(samples.astype(np.float64, copy=False), up, down)
    if out.size < n_target:
        out = np.pad(out, (0, n_target - out.size), mode="constant")
    elif out.size > n_target:
        out = out[:n_target]
    return np.asarray(out, dtype=samples.dtype)


def _trim_start(samples: np.ndarray, sample_rate: int, start_sec: float) -> np.ndarray:
    skip = _trimmed(samples.size, sample_rate, start_sec)
    return samples[skip:] if skip > 0 else samples


def _trimmed(n: int, sample_rate: int, start_sec: float) -> int:
    """How many of *n* samples ``_trim_start`` takes away."""
    if start_sec <= 0.0 or sample_rate <= 0 or n == 0:
        return 0
    return min(int(round(start_sec * sample_rate)), n - 1)


def _centered_moving_average(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if window <= 1:
        return x.copy()
    n = x.shape[0]
    c = np.empty(n + 1, dtype=np.float64)
    c[0] = 0.0
    np.cumsum(x, out=c[1:])
    left, right = window // 2, (window - 1) // 2 + 1
    a, b = min(left, n), max(min(left, n), n - right + 1)
    out = np.empty(n, dtype=np.float64)
    # Interior: full window, so plain slices instead of index gathers (same arithmetic).
    if b > a:
        out[a:b] = (c[a + right : b + right] - c[0 : b - a]) / float(window)
    # Edges, where the window is clipped to the recording.
    for part in (np.arange(0, a), np.arange(b, n)):
        if len(part):
            lo = np.maximum(0, part - left)
            hi = np.minimum(n, part + right)
            out[part] = (c[hi] - c[lo]) / (hi - lo)
    return out


def apply_bandpass_only(audio: np.ndarray, sample_rate: int, cfg: SignalConfig = SignalConfig()) -> np.ndarray:
    """Zero-phase Butterworth bandpass without hum removal (shared with playback audio)."""
    if audio.size == 0:
        return audio
    nyquist = 0.5 * sample_rate
    low, high = cfg.bandpass_low_hz / nyquist, cfg.bandpass_high_hz / nyquist
    if high >= 1.0 or low <= 0.0:
        return audio
    sos = butter(cfg.bandpass_order, [low, high], btype="band", output="sos")
    return sosfiltfilt(sos, audio)


def _detect_and_remove_hum(audio: np.ndarray, sample_rate: int, cfg: SignalConfig) -> Tuple[np.ndarray, Optional[float]]:
    if audio.size == 0 or not cfg.enable_hum_removal:
        return audio, None
    if cfg.hum_removal_skip_if_longer_than_min is not None and cfg.hum_removal_skip_if_longer_than_min > 0:
        if (audio.size / float(sample_rate)) / 60.0 > cfg.hum_removal_skip_if_longer_than_min:
            return audio, None
    try:
        nperseg = max(256, min(len(audio), int(sample_rate * cfg.hum_psd_window_sec)))
        freqs, psd = welch(audio, fs=sample_rate, nperseg=nperseg)
    except Exception as exc:
        logging.warning("Hum detection failed; continuing without it: %s", exc)
        return audio, None

    mask = (freqs >= cfg.hum_min_freq_hz) & (freqs <= cfg.hum_max_freq_hz)
    freqs_band, psd_band = freqs[mask], psd[mask]
    if freqs_band.size < 3:
        return audio, None

    psd_db = 10.0 * np.log10(psd_band + 1e-12)
    psd_rel = psd_db - float(np.median(psd_db))
    peak_idx, props = find_peaks(psd_rel, prominence=cfg.hum_min_prominence_db)
    proms = props.get("prominences")
    if peak_idx.size == 0 or proms is None or len(proms) == 0:
        return audio, None

    best_i = int(np.argmax(proms))
    best_prom = float(proms[best_i])
    second_best = float(np.partition(proms, -2)[-2]) if len(proms) > 1 else 0.0
    if second_best > 0.0 and (best_prom - second_best) < cfg.hum_min_prominence_over_second_db:
        return audio, None

    hum_hz = float(freqs_band[peak_idx[best_i]])
    if hum_hz <= 0.0 or hum_hz >= sample_rate / 2.0:
        return audio, None
    try:
        b, a = iirnotch(hum_hz / (sample_rate / 2.0), Q=cfg.hum_notch_q)
        return filtfilt(b, a, audio), hum_hz
    except Exception as exc:
        logging.warning("Hum removal at %.1f Hz failed; continuing without it: %s", hum_hz, exc)
        return audio, None


def _dense_troughs_interp(n: int, indices: np.ndarray, amplitudes: np.ndarray) -> np.ndarray:
    out = np.full(n, np.nan, dtype=np.float64)
    if indices.size == 0 or n <= 0:
        return out
    order = np.argsort(indices)
    idx, amp = indices[order], amplitudes[order]
    first = int(idx[0])
    if idx.size == 1:
        out[first:] = amp[0]
    else:
        xs = np.arange(first, n, dtype=np.float64)
        out[first:] = np.interp(xs, idx.astype(np.float64), amp, right=float(amp[-1]))
    return out


def _sorted_quantile(values: List[float], q: float) -> float:
    """``np.quantile`` of values that are sorted already, to the last bit."""
    at = (len(values) - 1) * q
    k = int(at)
    if k >= len(values) - 1:
        return values[-1]
    low, high, t = values[k], values[k + 1], at - k
    return high - (high - low) * (1.0 - t) if t >= 0.5 else low + (high - low) * t


def _rolling_quantile(y: np.ndarray, window: int, q: float, min_periods: int = 3) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(y, dtype=np.float64))
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    w = max(1, int(window))
    half_l = w // 2
    half_r = w - 1 - half_l
    out = np.full(n, np.nan, dtype=np.float64)

    fin = np.isfinite(arr)
    if np.all(fin) and n >= w:
        runs = [(0, n)]
    else:
        padded = np.concatenate(([False], fin, [False]))
        diff = np.diff(padded.astype(np.int8))
        runs = list(zip(np.flatnonzero(diff == 1).tolist(), np.flatnonzero(diff == -1).tolist()))

    pos_f = float(q) * (w - 1)
    k_lo, k_hi = int(math.floor(pos_f)), int(math.ceil(pos_f))
    frac = pos_f - k_lo

    handled = np.zeros(n, dtype=bool)
    for r0, r1 in runs:
        if r1 - r0 >= w:
            seg = arr[r0:r1]
            lo_v = rank_filter(seg, rank=k_lo, size=w, mode="nearest")
            q_seg = lo_v if k_hi == k_lo else lo_v + frac * (rank_filter(seg, rank=k_hi, size=w, mode="nearest") - lo_v)
            i0, i1 = r0 + half_l, r1 - half_r
            out[i0:i1] = q_seg[half_l : (r1 - r0) - half_r]
            handled[i0:i1] = True

    # Elsewhere the window is cut short or has gaps. It is kept sorted while it slides.
    window: List[float] = []
    was_lo = was_hi = 0
    for i in np.flatnonzero(~handled).tolist():
        lo, hi = max(0, i - half_l), min(n, i + half_r + 1)
        if lo >= was_hi:
            window = np.sort(arr[lo:hi][fin[lo:hi]]).tolist()
        else:
            for v in arr[was_hi:hi][fin[was_hi:hi]].tolist():
                insort(window, v)
            for v in arr[was_lo:lo][fin[was_lo:lo]].tolist():
                del window[bisect_left(window, v)]
        was_lo, was_hi = lo, hi
        if len(window) >= min_periods:
            out[i] = _sorted_quantile(window, float(q))

    fin_out = np.flatnonzero(np.isfinite(out))
    if fin_out.size == 0:
        return out
    if fin_out.size < n:
        pos = np.minimum(np.searchsorted(fin_out, np.arange(n), side="left"), fin_out.size - 1)
        out = out[fin_out[pos]]
    return out


def _prominent_peaks(x: np.ndarray, distance: int, min_prominence: float, window: int) -> np.ndarray:
    """Exactly ``find_peaks(x, distance=distance, prominence=min_prominence)[0]``, in linear time.

    SciPy measures each peak's prominence by scanning outward until it meets a higher sample,
    which on hour-long envelopes can run through most of the recording for every deep trough.
    A prominence measured inside a finite window can only be smaller than the true one, so any
    peak that already reaches *min_prominence* there is kept; only the rest get the full scan.
    """
    peaks = find_peaks(x, distance=distance)[0]
    if peaks.size == 0:
        return peaks
    with warnings.catch_warnings():
        # A window edge can cut a plateau to zero prominence; those peaks get the full scan below.
        warnings.filterwarnings("ignore", message="some peaks have a prominence of 0")
        keep = peak_prominences(x, peaks, wlen=window)[0] >= min_prominence
        unsure = np.flatnonzero(~keep)
        if unsure.size:
            keep[unsure] = peak_prominences(x, peaks[unsure])[0] >= min_prominence
    return peaks[keep]


def compute_dynamic_noise_floor(
    envelope: np.ndarray, sample_rate: int, cfg: SignalConfig = SignalConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate dynamic noise floor from sanitized inter-peak troughs."""
    env = np.asarray(envelope, dtype=np.float64)
    n = len(env)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.intp)
    min_dist = max(1, int(cfg.min_trough_distance_sec * sample_rate))
    prom_thresh = float(np.quantile(env, cfg.trough_prominence_quantile))
    troughs = _prominent_peaks(-env, min_dist, prom_thresh, window=int(20 * sample_rate) | 1)
    if len(troughs) < 5:
        fallback = float(np.quantile(env, cfg.noise_floor_quantile))
        return np.full(n, fallback, dtype=np.float64), np.asarray(troughs, dtype=np.intp)

    win = max(1, int(cfg.noise_window_sec * sample_rate))
    draft = _rolling_quantile(_dense_troughs_interp(n, troughs, env[troughs]), win, cfg.noise_floor_quantile)
    floor_at = draft[troughs]
    keep = np.isfinite(floor_at) & (env[troughs] <= cfg.trough_rejection_multiplier * floor_at)
    sanitized = troughs[keep]

    if len(sanitized) > 2:
        floor = _rolling_quantile(_dense_troughs_interp(n, sanitized, env[sanitized]), win, cfg.noise_floor_quantile)
    else:
        floor = draft
    if not np.any(np.isfinite(floor)):
        floor = np.full(n, float(np.quantile(env, 0.1)), dtype=np.float64)
    return np.ascontiguousarray(floor, dtype=np.float64), np.asarray(sanitized, dtype=np.intp)


def _merge_runs(runs: List[Tuple[int, int]], max_gap: int) -> List[Tuple[int, int]]:
    if not runs:
        return []
    ordered = sorted(runs, key=lambda t: (t[0], t[1]))
    out = [ordered[0]]
    for a, b in ordered[1:]:
        pa, pb = out[-1]
        if a - pb <= max_gap:
            out[-1] = (pa, max(pb, b))
        else:
            out.append((a, b))
    return out


def compute_noise_segments(
    inverse_band_envelope: Optional[np.ndarray],
    sample_rate: int,
    cfg: SignalConfig = SignalConfig(),
) -> Tuple[NoiseSegment, ...]:
    """Extract contiguous HF-noise intervals from the inverse-band envelope."""
    if inverse_band_envelope is None:
        return ()
    env = np.asarray(inverse_band_envelope, dtype=np.float64).ravel()
    n = int(env.size)
    if n < 2 or sample_rate <= 0:
        return ()
    fin = np.isfinite(env)
    if not np.any(fin):
        return ()

    gate_q = float(np.clip(cfg.noise_segment_gate_quantile, 0.0, 1.0))
    min_amp = max(0.0, cfg.noise_segment_gate_min_amplitude)
    threshold = float(np.quantile(env[fin], gate_q))
    noisy = fin & (env >= threshold) & (env > min_amp)

    padded = np.concatenate(([False], noisy, [False]))
    diff = np.diff(padded.astype(np.int8))
    runs = list(zip(np.flatnonzero(diff == 1).tolist(), np.flatnonzero(diff == -1).tolist()))

    merge_gap = max(0, int(round(cfg.noise_segment_merge_gap_ms * sample_rate / 1000.0)))
    min_samples = max(1, int(round(cfg.noise_segment_min_duration_ms * sample_rate / 1000.0)))
    pad = max(0, int(round(cfg.noise_segment_expand_ms * sample_rate / 1000.0)))

    merged = _merge_runs(runs, merge_gap)
    expanded = [(max(0, a - pad), min(n, b + pad)) for a, b in merged if b - a >= min_samples]
    merged_expanded = _merge_runs([(a, b) for a, b in expanded if b > a], merge_gap)

    if merged_expanded:
        coverage = sum(b - a for a, b in merged_expanded) / float(n)
        if coverage > float(np.clip(cfg.noise_segment_max_coverage, 0.0, 1.0)):
            logging.warning(
                "HF-noise intervals cover %.1f%% (> %.0f%% limit); skipping HF noise segmentation.",
                100.0 * coverage, 100.0 * cfg.noise_segment_max_coverage,
            )
            return ()

    sr_f = float(sample_rate)
    out: List[NoiseSegment] = []
    for a, b in merged_expanded:
        start_sec, end_sec = a / sr_f, b / sr_f
        if end_sec <= start_sec:
            continue
        chunk = env[a:b]
        chunk = chunk[np.isfinite(chunk)]
        out.append(NoiseSegment(
            start=start_sec,
            end=end_sec,
            duration_ms=round((b - a) / sr_f * 1000.0, 1),
            peak=round(float(np.max(chunk)) if chunk.size else 0.0, 4),
            mean=round(float(np.mean(chunk)) if chunk.size else 0.0, 4),
            threshold=round(threshold, 6),
            min_amplitude_gate=min_amp,
        ))
    return tuple(out)


def _compute_inverse_band_envelope(
    raw_samples: np.ndarray,
    raw_sr: int,
    analysis_sr: int,
    n_expect: int,
    cfg: SignalConfig,
) -> Optional[np.ndarray]:
    if cfg.bandpass_high_hz <= 0.0:
        return None
    taper_lo, taper_hi = cfg.inverse_band_taper_low_hz, cfg.inverse_band_taper_high_hz
    min_inv_sr = int(np.ceil(2.5 * taper_hi))
    try:
        if cfg.inverse_band_working_sample_rate is None or cfg.inverse_band_working_sample_rate <= 0:
            work_sr = raw_sr
            audio_work = raw_samples.astype(np.float64, copy=False)
        else:
            work_sr = int(max(cfg.inverse_band_working_sample_rate, min_inv_sr))
            audio_work = _resample(raw_samples, raw_sr, work_sr).astype(np.float64, copy=False)
        audio_work = _trim_start(audio_work, work_sr, max(0.0, cfg.analysis_start_sec))
    except Exception as exc:
        logging.warning(_NO_NOISE_ENVELOPE, exc)
        return None
    if audio_work.size == 0:
        return None

    nyquist = 0.5 * work_sr
    hi = max(taper_lo + 20.0, nyquist * 0.999) if taper_hi >= nyquist else taper_hi
    if taper_lo >= hi - 5.0:
        return None

    try:
        bands = [0.0, taper_lo, taper_lo, hi, hi, nyquist]
        desired = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        numtaps = max(51, min(801, int(3.5 * work_sr / max(hi - taper_lo, 50.0))))
        if numtaps % 2 == 0:
            numtaps += 1
        fir_b = firls(numtaps, bands, desired, fs=float(work_sr))
        hp = filtfilt(fir_b, 1.0, audio_work)
    except Exception as exc:
        logging.warning(_NO_NOISE_ENVELOPE, exc)
        return None
    if hp.size == 0:
        return None

    env_raw = _hilbert_envelope(hp)
    smooth_w = max(1, int(cfg.envelope_smooth_window_ms * work_sr / 1000.0))
    env_smooth = _centered_moving_average(env_raw, smooth_w)

    try:
        inv_env = _resample(env_smooth, work_sr, analysis_sr)
        if inv_env.size > n_expect:
            inv_env = inv_env[:n_expect].copy()
        elif inv_env.size < n_expect:
            inv_env = np.pad(inv_env, (0, n_expect - inv_env.size), mode="edge")
        return inv_env
    except Exception as exc:
        logging.warning(_NO_NOISE_ENVELOPE, exc)
        return None


def compute_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    cfg: SignalConfig = SignalConfig(),
) -> np.ndarray:
    """Per-recording robustly normalized 100 Hz log-power spectrogram over [low_hz, high_hz]."""
    arr = np.asarray(audio, dtype=np.float64)
    hop_f = sample_rate / float(cfg.frame_rate)
    if abs(hop_f - round(hop_f)) > 1e-9:
        raise ValueError(f"sample rate {sample_rate} Hz must be a multiple of frame_rate={cfg.frame_rate} Hz")
    hop = int(round(hop_f))
    n_fft = int(round(cfg.spectrogram_window_sec * sample_rate))
    n_frames = int(np.ceil(len(arr) / hop))
    if n_frames == 0:
        return np.zeros((0, 0), dtype=np.float32)
    padded = np.pad(arr, (n_fft // 2, n_fft // 2 + hop * n_frames), mode="constant")
    frames = sliding_window_view(padded, n_fft)[::hop][:n_frames]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    band = (freqs >= cfg.spectrogram_low_hz) & (freqs <= cfg.spectrogram_high_hz)
    log_power = np.log(spectrum[:, band] ** 2 + 1e-12)
    centre = np.median(log_power, axis=0)
    spread = np.subtract(*np.percentile(log_power, [75, 25], axis=0)) / 1.35
    return ((log_power - centre) / np.maximum(spread, 0.5)).astype(np.float32)


def condition_signal(audio: AudioSignal, cfg: SignalConfig = SignalConfig()) -> ConditionedSignal:
    """Pure signal conditioning: AudioSignal -> immutable ConditionedSignal."""
    with ThreadPoolExecutor(2) as pool:  # SciPy and NumPy let another thread run during their long steps
        return _condition(audio, cfg, pool)


def _condition(audio: AudioSignal, cfg: SignalConfig, pool: ThreadPoolExecutor) -> ConditionedSignal:
    target_sr = int(cfg.target_sample_rate)
    start_sec = max(0.0, float(cfg.analysis_start_sec))

    n = _resampled_length(audio.samples.size, audio.sample_rate, target_sr)
    n -= _trimmed(n, target_sr, start_sec)
    inverse = pool.submit(_compute_inverse_band_envelope, audio.samples, audio.sample_rate, target_sr, n, cfg)
    downsampled = _trim_start(_resample(audio.samples, audio.sample_rate, target_sr), target_sr, start_sec)

    notched, hum_hz = _detect_and_remove_hum(downsampled.astype(np.float64, copy=False), target_sr, cfg)
    nyquist = 0.5 * target_sr
    if cfg.bandpass_high_hz >= nyquist:
        raise ValueError(f"bandpass_high_hz={cfg.bandpass_high_hz} exceeds Nyquist {nyquist} Hz")

    sos = butter(cfg.bandpass_order, [cfg.bandpass_low_hz / nyquist, cfg.bandpass_high_hz / nyquist],
                 btype="band", output="sos")
    filtered = sosfiltfilt(sos, notched)
    spectrogram = pool.submit(compute_spectrogram, filtered, target_sr, cfg)

    env_raw = _hilbert_envelope(filtered)
    smooth_w = max(1, int(cfg.envelope_smooth_window_ms * target_sr / 1000.0))
    bandpass_env = _centered_moving_average(env_raw, smooth_w)

    inverse_env = inverse.result()
    noise_removed: Optional[np.ndarray] = None
    if inverse_env is not None and len(inverse_env) == len(bandpass_env):
        noise_removed = np.maximum(0.0, bandpass_env - inverse_env.astype(np.float64))

    primary_env = noise_removed if noise_removed is not None else bandpass_env
    noise_floor, troughs = compute_dynamic_noise_floor(primary_env, target_sr, cfg)
    noise_segments = compute_noise_segments(inverse_env, target_sr, cfg) if inverse_env is not None else ()

    return ConditionedSignal(
        bandpass_envelope=bandpass_env,
        sample_rate=target_sr,
        noise_floor=noise_floor,
        troughs=troughs,
        inverse_band_envelope=inverse_env,
        noise_removed_envelope=noise_removed,
        analysis_audio=filtered,
        spectrogram=spectrogram.result(),
        frame_rate=cfg.frame_rate,
        noise_segments=noise_segments,
        detected_hum_hz=hum_hz,
    )


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    """*x* with exactly *n* rows: resampling a piece can give one more or less."""
    if len(x) >= n:
        return x[:n]
    return np.pad(x, [(0, n - len(x))] + [(0, 0)] * (x.ndim - 1), mode="edge")


def condition_pieces(
    audio: AudioSignal, cuts: Sequence[float], cfg: SignalConfig = SignalConfig(),
) -> List[ConditionedSignal]:
    """Condition each stretch between *cuts* (seconds in *audio*) as a recording of its own.

    Pieces meet on spectrogram frames, so a cut moves by up to half a frame.
    """
    if not len(cuts):
        return [condition_signal(audio, cfg)]
    rate, frame_rate = audio.sample_rate, cfg.frame_rate
    start = max(0.0, float(cfg.analysis_start_sec))
    samples = _trim_start(audio.samples, rate, start)
    cfg = replace(cfg, analysis_start_sec=0.0)
    n_frames = len(samples) * frame_rate / rate
    shortest = _MIN_PIECE_SEC * frame_rate
    edges = [0]
    for frame in sorted(int(round((t - start) * frame_rate)) for t in cuts):
        if frame - edges[-1] >= shortest and n_frames - frame >= shortest:
            edges.append(frame)
    hop = cfg.target_sample_rate // frame_rate
    out: List[ConditionedSignal] = []
    for a, b in zip(edges, edges[1:] + [None]):
        last = None if b is None else int(round(b * rate / frame_rate))
        piece = condition_signal(AudioSignal(samples[int(round(a * rate / frame_rate)) : last], rate), cfg)
        if b is not None:
            n = (b - a) * hop
            inverse, removed = piece.inverse_band_envelope, piece.noise_removed_envelope
            piece = replace(
                piece,
                bandpass_envelope=_fit(piece.bandpass_envelope, n),
                noise_floor=_fit(piece.noise_floor, n),
                troughs=piece.troughs[piece.troughs < n],
                inverse_band_envelope=None if inverse is None else _fit(inverse, n),
                noise_removed_envelope=None if removed is None else _fit(removed, n),
                analysis_audio=_fit(piece.analysis_audio, n),
                spectrogram=_fit(piece.spectrogram, b - a),
            )
        out.append(piece)
    return out


def join_pieces(pieces: Sequence[ConditionedSignal]) -> ConditionedSignal:
    """The pieces of ``condition_pieces`` as one signal on the clock of the whole recording."""
    if len(pieces) == 1:
        return pieces[0]
    starts = np.r_[0, np.cumsum([p.n_samples for p in pieces])[:-1]]
    rate = pieces[0].sample_rate

    def join(name: str) -> np.ndarray:
        return np.concatenate([getattr(p, name) for p in pieces])

    has_inverse = any(p.inverse_band_envelope is not None for p in pieces)
    has_removed = any(p.noise_removed_envelope is not None for p in pieces)
    return replace(
        pieces[0],
        bandpass_envelope=join("bandpass_envelope"),
        noise_floor=join("noise_floor"),
        troughs=np.concatenate([p.troughs + start for p, start in zip(pieces, starts)]).astype(np.intp),
        # A piece without a noise envelope has no measured noise to remove.
        inverse_band_envelope=np.concatenate([
            np.zeros(p.n_samples) if p.inverse_band_envelope is None else p.inverse_band_envelope for p in pieces
        ]) if has_inverse else None,
        noise_removed_envelope=join("envelope") if has_removed else None,
        analysis_audio=join("analysis_audio"),
        spectrogram=join("spectrogram"),
        noise_segments=tuple(
            replace(s, start=s.start + start / rate, end=s.end + start / rate)
            for p, start in zip(pieces, starts) for s in p.noise_segments
        ),
        detected_hum_hz=next((p.detected_hum_hz for p in pieces if p.detected_hum_hz is not None), None),
        cuts=tuple(float(start) / rate for start in starts[1:]),
    )
