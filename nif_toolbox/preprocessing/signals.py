"""Signal preprocessing following O'Reilly et al. (iScience 2024) and EMG2Task.

Intermuscular ("envelope") mode
    full-wave amplitude, rectified |x| (default) or Hilbert |hilbert(x)|
    -> 4th-order zero-phase Butterworth low-pass (default 20 Hz)
    -> optional downsampling -> optional peak normalisation.

Frequency-band ("bands") mode (intramuscular / cross-frequency analyses)
    raw signal -> 4th-order zero-phase Butterworth band-pass per band -> x_band
    (band_filter="bandpass", default), or a zero-phase Butterworth high-pass at the
    lower edge followed by a low-pass at the upper edge (band_filter="hp_lp")
    (a band with low = high = 0 is the full wave: no band-pass, mean removed)
        amplitude = |z|, z = hilbert(x_band)   (band_amplitude="hilbert", default)
                  or |x_band|, the rectified band waveform  (band_amplitude="rectified")
        phase     = z / |z|  ->  2-D source [Re, Im] = [cos(phi), sin(phi)]
    The band waveform (or the full wave) is either rectified or Hilbert-transformed:
    nothing is rectified before the band-pass, and the Hilbert transform (phase,
    Hilbert amplitude) is always of the unrectified waveform.

Trials can then be time-normalised to a common length (cubic spline, as in the
papers) and optionally integrated in uniform bins (trapz, EMG2Task example).
Task parameters are interpolated with cubic splines to match.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, hilbert, sosfiltfilt

DEFAULT_BANDS = [
    ("Delta", 0.1, 4.0),
    ("Theta", 4.0, 8.0),
    ("Alpha", 8.0, 12.0),
    ("Beta", 12.0, 30.0),
    ("LowGamma", 30.0, 60.0),
    ("HighGamma", 60.0, 80.0),
]


@dataclass
class Band:
    name: str
    low: float
    high: float
    amplitude: bool = True
    phase: bool = False

    @property
    def full_wave(self):
        """low = high = 0: the un-band-passed full wave (mean removed), no filter."""
        return self.low <= 0 and self.high <= 0


@dataclass
class PreprocessConfig:
    fs: float = 1000.0
    mode: str = "envelope"            # 'envelope' | 'bands' | 'none'
    rectify: bool = True
    lp_cutoff: float = 20.0
    filter_order: int = 4
    bands: list[Band] = field(default_factory=lambda: [Band(n, lo, hi) for n, lo, hi in DEFAULT_BANDS])
    downsample_fs: float | None = None     # envelope mode only
    peak_normalise: bool = False           # per channel, across trials (amplitude-type features)
    time_normalise: int | None = None      # common trial length (cubic spline); required for space-time
    bin_step: int | None = None            # trapz integration step after time normalisation
    phase_2d: bool = True                  # phase as one 2-variable source z/|z| = [cos, sin];
                                           # False: cos and sin as two separate scalar features
    band_amplitude: str = "hilbert"        # bands mode amplitude: 'hilbert' |z| or 'rectified' |x_band|
    envelope_amplitude: str = "rectified"  # envelope mode, full wave before the low-pass (when rectify):
                                           # 'rectified' |x| or 'hilbert' |hilbert(x)|
    band_filter: str = "bandpass"          # bands mode: 'bandpass' (Butterworth band-pass) or
                                           # 'hp_lp' (Butterworth high-pass then low-pass)

    def __post_init__(self):
        if self.band_amplitude not in ("hilbert", "rectified"):
            raise ValueError("band_amplitude must be 'hilbert' or 'rectified'")
        if self.envelope_amplitude not in ("hilbert", "rectified"):
            raise ValueError("envelope_amplitude must be 'hilbert' or 'rectified'")
        if self.band_filter not in ("bandpass", "hp_lp"):
            raise ValueError("band_filter must be 'bandpass' or 'hp_lp'")

@dataclass
class Node:
    muscle: int
    muscle_name: str
    band: str        # 'Envelope', 'Raw' or band name
    kind: str        # 'env' | 'raw' | 'amp' | 'phase' (2-D) | 'phase_cos' | 'phase_sin'
    dim: int

    @property
    def feature(self):
        return (self.band, self.kind)

    @property
    def feature_label(self):
        return feature_label(self.band, self.kind)

    @property
    def label(self):
        return f"{self.muscle_name}|{self.feature_label}"

    @property
    def is_phase(self):
        return self.kind in PHASE_KINDS


@dataclass
class FeatureSet:
    nodes: list[Node]
    trials: list[np.ndarray]           # each (samples, total_cols)
    task_trials: list[np.ndarray] | None
    task_names: list[str] | None
    muscle_names: list[str]
    fs: float
    task_categories: list | None = None   # per task parameter: original values when discrete (the data hold
                                          # the codes 0 .. N-1), None when continuous

    def task_discrete(self, i):
        """True when task parameter ``i`` is discrete (CMI: gccmi_ccd)."""
        c = self.task_categories
        return bool(c) and i < len(c) and c[i] is not None

    def task_values(self):
        """Task trials with discrete codes mapped back to their original values."""
        if self.task_trials is None or not any(c is not None for c in (self.task_categories or [])):
            return self.task_trials
        out = []
        for t in self.task_trials:
            t = np.array(t, dtype=np.float64)
            for i, u in enumerate(self.task_categories):
                if u is not None and i < t.shape[1]:
                    ok = np.isfinite(t[:, i])
                    t[ok, i] = np.asarray(u)[t[ok, i].astype(int)]
            out.append(t)
        return out

    @property
    def slices(self):
        out, s = [], 0
        for nd in self.nodes:
            out.append((s, s + nd.dim))
            s += nd.dim
        return out

    @property
    def features(self):
        return list(dict.fromkeys(nd.feature for nd in self.nodes))

    def equal_length(self):
        return len({len(t) for t in self.trials}) == 1

    def stacked(self):
        X = np.vstack(self.trials)
        Y = np.vstack(self.task_trials) if self.task_trials is not None else None
        return X, Y

    def tensor(self):
        """[T x cols x trials] and [T x P x trials]; trials must have equal length."""
        if not self.equal_length():
            raise ValueError("Space-time analysis needs equal-length trials: enable time normalisation.")
        X = np.stack(self.trials, axis=2)
        Y = np.stack(self.task_trials, axis=2) if self.task_trials is not None else None
        return X, Y


PHASE_KINDS = ("phase", "phase_cos", "phase_sin")
KIND_LABELS = {"amp": "Amp", "phase": "Phase", "phase_cos": "Phase cos", "phase_sin": "Phase sin"}


def feature_label(band, kind):
    if kind in ("env", "raw"):
        return band
    return f"{band}-{KIND_LABELS[kind]}"


# ---------------------------------------------------------------------------
def _sos(order, cutoff, fs, btype):
    nyq = fs / 2.0
    wn = np.asarray(cutoff, dtype=float) / nyq
    return butter(order, wn, btype=btype, output="sos")


def lowpass_envelope(x, fs, cutoff=20.0, order=4, rectify=True, amplitude="rectified"):
    """Full-wave amplitude (rectified |x| or Hilbert |hilbert(x)|; rectify=False: raw) -> low-pass."""
    if rectify:
        x = np.abs(hilbert(x - x.mean(axis=0), axis=0)) if amplitude == "hilbert" else np.abs(x)
    return sosfiltfilt(_sos(order, cutoff, fs, "low"), x, axis=0)


def bandpass(x, fs, low, high, order=4, design="bandpass"):
    """Zero-phase Butterworth band: one band-pass design, or ('hp_lp') a high-pass at
    `low` followed by a low-pass at `high`, each of the given order."""
    if design == "hp_lp":
        x = sosfiltfilt(_sos(order, low, fs, "high"), x, axis=0)
        return sosfiltfilt(_sos(order, high, fs, "low"), x, axis=0)
    return sosfiltfilt(_sos(order, [low, high], fs, "band"), x, axis=0)


def amplitude_phase(xb):
    """Analytic signal -> amplitude |z| and unit phase vector z/|z| as (cos, sin)."""
    z = hilbert(xb, axis=0)
    amp = np.abs(z)
    u = z / np.maximum(amp, np.finfo(float).eps)
    return amp, np.real(u), np.imag(u)


def _resample(x, n_new):
    n = x.shape[0]
    if n == n_new:
        return x
    t = np.linspace(0, 1, n)
    t_new = np.linspace(0, 1, n_new)
    return CubicSpline(t, x, axis=0)(t_new)


def _resample_task(t, n_new, disc):
    """Resample task columns: cubic spline for continuous ones, nearest sample for discrete
    ones (category codes are never interpolated)."""
    out = _resample(t, n_new)
    if any(disc) and t.shape[0] != n_new:
        idx = np.rint(np.linspace(0, t.shape[0] - 1, n_new)).astype(int)
        for i, d in enumerate(disc):
            if d:
                out[:, i] = t[idx, i]
    return out


def _bin_task(t, step, disc):
    """Bin task columns: mean for continuous ones, most frequent code for discrete ones."""
    out = _bin(t, step, "mean")
    for i, d in enumerate(disc):
        if d:
            for j, s in enumerate(range(0, len(out) * step, step)):
                seg = t[s:s + step, i]
                seg = seg[np.isfinite(seg)]
                if len(seg):
                    v, n = np.unique(seg, return_counts=True)
                    out[j, i] = v[np.argmax(n)]
                else:
                    out[j, i] = np.nan
    return out


def _bin(x, step, how="trapz"):
    n = (x.shape[0] // step) * step
    out = []
    for s in range(0, n, step):
        seg = x[s:s + step]
        out.append(np.trapezoid(seg, axis=0) if how == "trapz" else seg.mean(axis=0))
    return np.array(out)


def _renorm_phase(X, nodes):
    """Re-project interpolated/binned (cos, sin) pairs onto the unit circle."""
    s = 0
    for nd in nodes:
        if nd.kind in ("phase", "phase_cos"):          # cos column followed by sin column
            c, sn = X[:, s], X[:, s + 1]
            r = np.maximum(np.hypot(c, sn), np.finfo(float).eps)
            X[:, s], X[:, s + 1] = c / r, sn / r
        s += nd.dim
    return X


def preprocess(emg_trials, task_trials, channel_names, task_names, cfg: PreprocessConfig,
               channels: list[int] | None = None, task_categories: list | None = None) -> FeatureSet:
    """Turn raw per-trial signals into a FeatureSet of nodes. ``task_categories`` (from
    io.loaders.classify_tasks): discrete task parameters, which are resampled by nearest sample
    and binned by the most frequent code instead of being interpolated or averaged."""
    n_task = 0 if task_trials is None else np.asarray(task_trials[0]).shape[1]
    disc = [bool(task_categories) and i < len(task_categories) and task_categories[i] is not None
            for i in range(n_task)]
    channels = list(range(emg_trials[0].shape[1])) if channels is None else list(channels)
    names = [channel_names[c] for c in channels]
    fs = cfg.fs
    nodes: list[Node] = []

    if cfg.mode == "envelope":
        for mi, nm in enumerate(names):
            nodes.append(Node(mi, nm, "Envelope", "env", 1))
    elif cfg.mode == "bands":
        valid = []
        for b in cfg.bands:
            if not (b.amplitude or b.phase):
                continue
            if not b.full_wave and b.high >= fs / 2:
                warnings.warn(f"Band {b.name} ({b.low}-{b.high} Hz) exceeds Nyquist ({fs / 2} Hz); skipped.")
                continue
            valid.append(b)
        for mi, nm in enumerate(names):
            for b in valid:
                if b.amplitude:
                    nodes.append(Node(mi, nm, b.name, "amp", 1))
                if b.phase and cfg.phase_2d:
                    nodes.append(Node(mi, nm, b.name, "phase", 2))
                elif b.phase:
                    nodes.append(Node(mi, nm, b.name, "phase_cos", 1))
                    nodes.append(Node(mi, nm, b.name, "phase_sin", 1))
        bands = valid
    else:
        for mi, nm in enumerate(names):
            nodes.append(Node(mi, nm, "Raw", "raw", 1))

    out_trials, out_task = [], []
    fs_out = fs
    for k, raw in enumerate(emg_trials):
        x = np.asarray(raw, dtype=np.float64)[:, channels]
        tk = None if task_trials is None else np.asarray(task_trials[k], dtype=np.float64)
        if cfg.mode == "envelope":
            X = lowpass_envelope(x, fs, cfg.lp_cutoff, cfg.filter_order, cfg.rectify, cfg.envelope_amplitude)
            if cfg.downsample_fs and cfg.downsample_fs < fs:
                n_new = max(2, int(round(len(X) * cfg.downsample_fs / fs)))
                X = _resample(X, n_new)
                if tk is not None:
                    tk = _resample_task(tk, n_new, disc)
                fs_out = cfg.downsample_fs
        elif cfg.mode == "bands":
            cols = [[] for _ in range(len(names))]
            for b in bands:
                xb = x - x.mean(axis=0) if b.full_wave else bandpass(x, fs, b.low, b.high, cfg.filter_order,
                                                                           cfg.band_filter)
                amp, c, s = amplitude_phase(xb)          # Hilbert of the unrectified band waveform
                if cfg.band_amplitude == "rectified":
                    amp = np.abs(xb)                      # rectified band-specific waveform
                for mi in range(len(names)):
                    if b.amplitude:
                        cols[mi].append(amp[:, mi:mi + 1])
                    if b.phase:
                        cols[mi].append(np.column_stack([c[:, mi], s[:, mi]]))
            X = np.hstack([np.hstack(cm) for cm in cols])
        else:
            X = x.copy()
        out_trials.append(X)
        out_task.append(tk)

    # peak normalisation of amplitude-type columns, per channel across trials
    if cfg.peak_normalise:
        s = 0
        for nd in nodes:
            if nd.kind in ("env", "amp", "raw"):
                peak = max(np.nanmax(np.abs(t[:, s])) for t in out_trials)
                if peak > 0:
                    for t in out_trials:
                        t[:, s] /= peak
            s += nd.dim

    if cfg.time_normalise:
        out_trials = [_renorm_phase(_resample(t, cfg.time_normalise), nodes) for t in out_trials]
        if task_trials is not None:
            out_task = [_resample_task(t, cfg.time_normalise, disc) for t in out_task]
    if cfg.bin_step and cfg.bin_step > 1:
        out_trials = [_renorm_phase(_bin(t, cfg.bin_step, "trapz"), nodes) for t in out_trials]
        if task_trials is not None:
            out_task = [_bin_task(t, cfg.bin_step, disc) for t in out_task]

    return FeatureSet(nodes=nodes, trials=out_trials,
                      task_trials=None if task_trials is None else out_task,
                      task_names=task_names, muscle_names=names, fs=fs_out,
                      task_categories=None if task_trials is None or not any(disc) else
                      [list(task_categories[i]) if d else None for i, d in enumerate(disc)])
