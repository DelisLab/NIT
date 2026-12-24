"""Load time-series and task/clinical files (.csv, .mat, .npy, .npz).

Conventions
-----------
* Time-series (signal) files: rows = samples, columns = channels. Trials may be
  stacked vertically (split by number of trials, trial length or a trial-ID
  column), or the file may hold a 3-D array [timepoints x channels x trials].
* Task files: one column per task parameter. Rows can be per sample (same
  rows as the signal file), per trial (broadcast across time), or a 3-D array
  [timepoints x parameters x trials].
* Clinical files (NICF): one value per participant (rows = participants).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class LoadedArray:
    data: np.ndarray
    names: list[str] | None = None
    source: str = ""
    variable: str | None = None


def list_variables(path) -> list[str]:
    """Names of numeric arrays in a .mat/.npz file (empty for csv/npy)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".npz":
        with np.load(p, allow_pickle=False) as z:
            return [k for k in z.files if np.issubdtype(z[k].dtype, np.number)]
    if ext == ".mat":
        try:
            from scipy.io import whosmat
            return [n for n, shape, cls in whosmat(str(p))
                    if cls in ("double", "single", "int8", "int16", "int32", "int64",
                               "uint8", "uint16", "uint32", "uint64", "logical")]
        except (NotImplementedError, ValueError):
            import h5py
            names = []
            with h5py.File(p, "r") as f:
                f.visititems(lambda n, o: names.append(n)
                             if isinstance(o, h5py.Dataset) and np.issubdtype(o.dtype, np.number)
                             else None)
            return names
    return []


def load_array(path, variable: str | None = None) -> LoadedArray:
    p = Path(path)
    ext = p.suffix.lower()
    names = None
    if ext in (".csv", ".txt", ".tsv"):
        import pandas as pd
        # .csv -> comma, .tsv -> tab, .txt -> sniff (whitespace/semicolon/comma)
        sep = "\t" if ext == ".tsv" else ("," if ext == ".csv" else r"[\s,;]+")
        engine = "python" if ext == ".txt" else "c"     # the fast C parser; a regex separator needs python
        df = pd.read_csv(p, sep=sep, engine=engine)
        # header detection: if every column name parses as a number, there was no header
        try:
            [float(c) for c in df.columns]
            df = pd.read_csv(p, sep=sep, engine=engine, header=None)
        except ValueError:
            names = [str(c) for c in df.columns]
        data = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    elif ext == ".npy":
        data = np.load(p, allow_pickle=False).astype(np.float64)
    elif ext == ".npz":
        with np.load(p, allow_pickle=False) as z:
            key = variable or next(k for k in z.files if np.issubdtype(z[k].dtype, np.number))
            data = z[key].astype(np.float64)
            variable = key
    elif ext == ".mat":
        try:
            from scipy.io import loadmat
            m = loadmat(str(p))
            keys = [k for k in m if not k.startswith("__")
                    and isinstance(m[k], np.ndarray) and np.issubdtype(m[k].dtype, np.number)]
            key = variable or (keys[0] if keys else None)
            if key is None:
                raise ValueError("No numeric array found in .mat file")
            data = np.asarray(m[key], dtype=np.float64)
            variable = key
        except NotImplementedError:  # v7.3 (HDF5)
            import h5py
            with h5py.File(p, "r") as f:
                key = variable or list_variables(p)[0]
                data = np.asarray(f[key], dtype=np.float64)
                data = data.transpose(tuple(range(data.ndim))[::-1])  # MATLAB column-major
                variable = key
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    if data.ndim == 1:
        data = data[:, None]
    return LoadedArray(data=data, names=names, source=str(p), variable=variable)


# ---------------------------------------------------------------------------
@dataclass
class TrialSpec:
    """How to split a stacked 2-D array into trials."""
    mode: str = "single"      # 'single' | 'n_trials' | 'trial_length' | 'id_column' | '3d'
    value: int | None = None  # n_trials / trial length / id column index


def split_trials(data: np.ndarray, spec: TrialSpec):
    """Return (list of trials [samples x channels], kept column indices)."""
    if data.ndim == 3:  # [T x C x trials]
        return [data[:, :, k] for k in range(data.shape[2])], list(range(data.shape[1]))
    cols = list(range(data.shape[1]))
    if spec.mode == "single":
        return [data], cols
    if spec.mode == "n_trials":
        n = int(spec.value)
        if data.shape[0] % n:
            raise ValueError(f"{data.shape[0]} rows cannot be split into {n} equal trials")
        L = data.shape[0] // n
        return [data[k * L:(k + 1) * L] for k in range(n)], cols
    if spec.mode == "trial_length":
        L = int(spec.value)
        if data.shape[0] % L:
            raise ValueError(f"{data.shape[0]} rows is not a multiple of trial length {L}")
        return [data[k:k + L] for k in range(0, data.shape[0], L)], cols
    if spec.mode == "id_column":
        c = int(spec.value)
        ids = data[:, c]
        cols = [i for i in cols if i != c]
        uniq = list(dict.fromkeys(ids[~np.isnan(ids)]))  # preserves first-appearance order
        return [data[ids == u][:, cols] for u in uniq], cols
    raise ValueError(f"Unknown trial mode {spec.mode}")


def split_task_like(task: np.ndarray, emg_trials: list[np.ndarray], spec: TrialSpec,
                    emg_rows: int | None = None):
    """Split a task array to match the signal trials.

    Accepts per-sample (rows == signal rows), per-trial (rows == n trials,
    broadcast across time) or 3-D [T x P x trials] task arrays.
    """
    n_tr = len(emg_trials)
    if task.ndim == 3:
        if task.shape[2] != n_tr:
            raise ValueError("3-D task array must have the same number of trials as the signals")
        return [task[:, :, k] for k in range(n_tr)]
    total = sum(len(t) for t in emg_trials)
    if task.shape[0] == n_tr and (n_tr != total):
        return [np.repeat(task[k:k + 1], len(emg_trials[k]), axis=0) for k in range(n_tr)]
    if spec.mode == "id_column" and emg_rows is not None and task.shape[0] == emg_rows:
        # same row layout as the EMG file, trials already split by EMG ids
        out, s = [], 0
        for t in emg_trials:
            out.append(task[s:s + len(t)])
            s += len(t)
        return out
    if task.shape[0] == total:
        out, s = [], 0
        for t in emg_trials:
            out.append(task[s:s + len(t)])
            s += len(t)
        return out
    raise ValueError(
        f"Task rows ({task.shape[0]}) match neither the signal samples ({total}) nor the number of trials ({n_tr})")


def _layout(arr: "LoadedArray", spec: TrialSpec) -> dict:
    """What is needed to write data back in the same format as ``arr`` was read from."""
    return {"ext": Path(arr.source).suffix.lower(), "variable": arr.variable, "names": arr.names,
            "ndim": arr.data.ndim, "trial_mode": spec.mode, "trial_value": spec.value}


@dataclass
class Participant:
    name: str
    emg_path: str
    task_path: str | None = None
    emg_var: str | None = None
    task_var: str | None = None
    trial_spec: TrialSpec = field(default_factory=TrialSpec)
    task_columns: list[int] | None = None   # subset of task parameters to use
    # filled by load()
    emg_trials: list | None = None
    task_trials: list | None = None
    channel_names: list[str] | None = None
    task_names: list[str] | None = None
    task_categories: list | None = None     # per task parameter: its original values when discrete
                                            # (recoded 0 .. N-1, see classify_tasks), else None
    # how the input files were laid out, so processed data can be written back the same way
    emg_layout: dict | None = None
    task_layout: dict | None = None

    def load(self):
        self.task_categories = None
        emg = load_array(self.emg_path, self.emg_var)
        trials, cols = split_trials(emg.data, self.trial_spec)
        self.emg_trials = trials
        self.emg_layout = _layout(emg, self.trial_spec)
        if emg.data.ndim == 2 and self.trial_spec.mode == "id_column":
            c = int(self.trial_spec.value)
            ids = emg.data[:, c]
            self.emg_layout.update(id_column=c, trial_ids=list(dict.fromkeys(ids[~np.isnan(ids)])),
                                   id_name=emg.names[c] if emg.names else None)
        if emg.names:
            self.channel_names = [emg.names[c] for c in cols]
        else:
            self.channel_names = [f"Ch{c + 1}" for c in range(trials[0].shape[1])]
        if self.task_path:
            task = load_array(self.task_path, self.task_var)
            tt = split_task_like(task.data, trials, self.trial_spec, emg.data.shape[0])
            total = sum(len(t) for t in trials)
            self.task_layout = _layout(task, self.trial_spec)
            self.task_layout["rows"] = ("3d" if task.data.ndim == 3 else
                                        "per_trial" if task.data.shape[0] == len(trials) != total else "per_sample")
            self.task_layout["columns"] = self.task_columns
            if self.task_columns:
                tt = [t[:, self.task_columns] for t in tt]
            self.task_trials = tt
            n_p = tt[0].shape[1]
            if task.names:
                base = [task.names[c] for c in (self.task_columns or range(len(task.names)))]
                self.task_names = base[:n_p]
            else:
                self.task_names = [f"Task{c + 1}" for c in range(n_p)]
        return self


MAX_TASK_CATEGORIES = 10      # gcmi's gccmi_ccd: a task parameter with at most this many values is discrete


def classify_tasks(participants, max_categories=MAX_TASK_CATEGORIES):
    """Decide, per task parameter and over all participants together, whether it is discrete:
    2 .. ``max_categories`` distinct values (missing values ignored). A discrete parameter is
    recoded in place to the category codes 0 .. N-1 (ascending original values), as gcmi's
    gccmi_ccd needs; anything else stays continuous. Sets ``task_categories`` on every participant
    (original values per discrete parameter, None for continuous) and returns it."""
    parts = [p for p in participants if p.task_trials]
    if not parts:
        return []
    n = min(t.shape[1] for p in parts for t in p.task_trials)
    for p in parts:
        p.task_trials = [np.array(t, dtype=np.float64) for t in p.task_trials]
    cats = []
    for c in range(n):
        v = np.concatenate([t[:, c] for p in parts for t in p.task_trials])
        u = np.unique(np.round(v[np.isfinite(v)], 9))
        if not 2 <= len(u) <= max_categories:
            cats.append(None)
            continue
        for p in parts:
            for t in p.task_trials:
                ok = np.isfinite(t[:, c])
                t[ok, c] = np.searchsorted(u, np.round(t[ok, c], 9))
        cats.append([float(x) for x in u])
    cats += [None] * (max(t.shape[1] for p in parts for t in p.task_trials) - n)
    for p in parts:
        p.task_categories = list(cats)
    return cats


def load_clinical(path, variable=None, column: int = 0) -> np.ndarray:
    a = load_array(path, variable).data
    if a.ndim == 2 and a.shape[1] > 1 and a.shape[0] == 1:
        a = a.T
    return np.asarray(a[:, column], dtype=np.float64)


# ---------------------------------------------------------------------------
# Clinical tables: a spreadsheet of many variables, one row per participant
TABLE_EXTENSIONS = (".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".mat", ".npy", ".npz")


def excel_sheets(path) -> list[str]:
    """Sheet names of an Excel workbook (empty for other files)."""
    if Path(path).suffix.lower() not in (".xlsx", ".xlsm"):
        return []
    import pandas as pd
    with pd.ExcelFile(path, engine="openpyxl") as x:
        return [str(s) for s in x.sheet_names]


def read_table(path, sheet=None):
    """A table with named columns, text kept: .csv/.tsv/.txt, Excel (.xlsx/.xlsm; ``sheet``: name, default
    the first) or a numeric .mat/.npy/.npz array. A first row of numbers only is data, not a header."""
    import pandas as pd
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".xls":
        raise ValueError("Old .xls workbooks cannot be read: save the file as .xlsx (or .csv) in Excel.")
    if ext in (".xlsx", ".xlsm"):
        def read(header):
            return pd.read_excel(p, sheet_name=sheet if sheet is not None else 0, header=header, engine="openpyxl")
    elif ext in (".csv", ".tsv", ".txt"):
        sep = "\t" if ext == ".tsv" else ("," if ext == ".csv" else r"[\s,;]+")
        engine = "python" if ext == ".txt" else "c"

        def read(header):
            return pd.read_csv(p, sep=sep, engine=engine, header=header)
    else:
        a = load_array(path)
        d = a.data if a.data.ndim == 2 else a.data.reshape(len(a.data), -1)
        if d.shape[0] == 1 and d.shape[1] > 1:
            d = d.T
        return pd.DataFrame(d, columns=a.names or [f"Column {i + 1}" for i in range(d.shape[1])])
    df = read(0)
    try:
        [float(c) for c in df.columns]
        df = read(None)
        df.columns = [f"Column {i + 1}" for i in range(df.shape[1])]
    except (TypeError, ValueError):
        df.columns = [str(c) if not str(c).startswith("Unnamed:") else f"Column {i + 1}"
                      for i, c in enumerate(df.columns)]
    df = df.dropna(how="all")                       # blank rows at the end of a sheet
    return df.reset_index(drop=True)


def _id_text(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        v = int(v)                                  # 7.0 read from a sheet -> "7"
    return str(v).strip().lower()


def _contains(name, code):
    """``code`` occurs in ``name`` as a whole piece (not inside a longer run of letters or of digits)."""
    i = name.find(code)
    while i >= 0:
        before = name[i - 1] if i else ""
        after = name[i + len(code)] if i + len(code) < len(name) else ""
        # a letter next to a number also separates pieces: code 7 is found in S7 but not in S17 or S70
        if (not before.isalnum() or (before.isalpha() and code[0].isdigit())) and \
                (not after.isalnum() or (after.isalpha() and code[-1].isdigit())):
            return True
        i = name.find(code, i + 1)
    return False


def _match_core(participants, ids):
    """Rows of every participant (None when it has no row or two codes match equally well), plus the
    participants without a row and those with an unclear match. See :func:`_match_rows`."""
    codes = [_id_text(v) for v in ids]
    where = {}
    for i, c in enumerate(codes):
        if c:
            where.setdefault(c, []).append(i)
    out, lost, unclear = [], [], []
    for nm in participants:
        n = _id_text(nm)
        if n in where:
            hit = [n]
        else:
            hit = [c for c in where if _contains(n, c) or _contains(c, n)]
            if hit:
                best = max(len(c) for c in hit)
                hit = [c for c in hit if len(c) == best]
        if not hit:
            lost.append(str(nm))
            out.append(None)
        elif len(hit) > 1:
            unclear.append(f"{nm} ({', '.join(sorted(str(ids[where[c][0]]) for c in hit))})")
            out.append(None)
        else:
            out.append(np.asarray(where[hit[0]], dtype=np.int64))
    return out, lost, unclear


def _match_rows(participants, ids):
    """For every participant, all rows holding its code (a code may repeat, e.g. one row per trial).

    A row matches a participant when its code equals the name, or appears in it as a whole piece
    (``P01-T2_L`` matches ``emg_P01-T2_L``); the longest matching code wins. Case and
    surrounding spaces are ignored. Raises ValueError naming participants with no row, or matching two
    different codes equally well.
    """
    out, lost, unclear = _match_core(participants, ids)
    msg = []
    if lost:
        msg.append(f"{len(lost)} participant(s) have no row: " + ", ".join(lost[:8]) + (" …" if len(lost) > 8 else ""))
    if unclear:
        msg.append(f"{len(unclear)} participant(s) match two different codes: "
                   + "; ".join(unclear[:5]) + (" …" if len(unclear) > 5 else ""))
    if msg:
        raise ValueError(". ".join(msg) + ".")
    return out


def best_id_column(participants, table, columns=None):
    """The column of ``table`` that best tells the participants apart, or None if none matches any.

    Columns are ranked by how many participants they match, then by how many different sets of rows
    those participants get: a recording code (``P01-T2_L``) beats a person code (``P01``) that
    gives every session and side of one person the same rows.
    """
    best, score = None, (0, 0)
    for c in (columns if columns is not None else list(table.columns)):
        vals = table[c].tolist()
        if not any(isinstance(v, str) for v in vals) and \
                not all(_id_text(v).isdigit() or not _id_text(v) for v in vals):
            continue                                # measured numbers, not codes
        rows, _, _ = _match_core(participants, vals)
        got = [tuple(r) for r in rows if r is not None]
        sc = (len(got), len(set(got)))
        if sc > score:
            best, score = c, sc
    return best


def match_ids(participants, ids):
    """Row of ``ids`` for every participant (the first, when its code repeats). See :func:`_match_rows`."""
    return np.asarray([r[0] for r in _match_rows(participants, ids)], dtype=np.int64)


COMBINE = {"mean": "Average them (mean)", "median": "Take their median",
           "agree": "Stop unless they agree"}


def match_values(participants, ids, values, combine="mean"):
    """One value per participant from a table matched by code (see :func:`_match_rows`).

    A code may repeat (one row per trial, stride, visit, ...). ``combine`` says what to do with its
    rows: ``"mean"`` or ``"median"`` of their values, or ``"agree"``: they must all be the same, else a
    ValueError names the participants whose rows differ. Empty cells are ignored; a participant with
    only empty cells gets NaN (reported as missing by the caller).
    Returns (values, info): info["repeated"] counts participants on several rows, info["differ"] those
    whose rows differ, and info["shared"] lists groups of participants given the very same rows (the
    ID column is then too broad, e.g. a person code for recordings made per session or side).
    """
    if combine not in COMBINE:
        raise ValueError(f"combine must be one of {', '.join(COMBINE)}")
    values = np.asarray(values, dtype=np.float64)
    rows = _match_rows(participants, ids)
    out, differ, repeated = [], [], 0
    for nm, r in zip(participants, rows):
        v = values[r]
        v = v[~np.isnan(v)]
        repeated += len(r) > 1
        if len(v) and not np.allclose(v, v[0], rtol=1e-9, atol=1e-12):
            differ.append(f"{nm} ({', '.join(f'{x:g}' for x in np.unique(v)[:4])}"
                          f"{', …' if len(np.unique(v)) > 4 else ''})")
        if not len(v):
            out.append(np.nan)
        else:
            out.append(np.median(v) if combine == "median" else v.mean() if combine == "mean" else v[0])
    if differ and combine == "agree":
        raise ValueError(f"{len(differ)} participant(s) have rows with different values: "
                         + "; ".join(differ[:5]) + (" …" if len(differ) > 5 else "")
                         + ". Choose to average them, or give one value per participant in the file.")
    groups = {}
    for nm, r in zip(participants, rows):
        groups.setdefault(tuple(r), []).append(str(nm))
    shared = [g for g in groups.values() if len(g) > 1]
    return np.asarray(out), {"repeated": repeated, "differ": len(differ), "shared": shared}
