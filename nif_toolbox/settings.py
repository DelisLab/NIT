"""Analysis settings as one JSON record.

The same format is written next to every export (``nif_pid_settings.json``, ``nicf_settings.json``) and by
File > Save settings in the GUI, and can be read back with File > Load settings. Sections:

* ``data``: participant files, sampling rate, trial structure and task columns
* ``preprocessing``: every field of :class:`PreprocessConfig` plus the channels included
* ``functional_networks``: every field of :class:`PIDConfig`
* ``nicf``: every field of :class:`NICFConfig` plus the feature source and clinical measure

A section is ``null`` when it does not apply (for example NICF run on a feature file has no preprocessing).
"""
from __future__ import annotations

import dataclasses
import json
from datetime import datetime
from pathlib import Path

import numpy as np

FORMAT = "nit_settings"
OLD_FORMATS = ("nif_toolbox_settings",)    # written before the toolbox was renamed NIT
FORMAT_VERSION = 1


def _jsonable(x):
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _jsonable(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x


def _fields(cls, d):
    """Keep only keys that are fields of the dataclass (older or newer files load safely)."""
    names = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in (d or {}).items() if k in names}


# ---------------------------------------------------------------------------
# sections
def data_section(participants, fs, trial_mode, trial_value, task_columns):
    return {
        "sampling_rate_hz": float(fs),
        "trial_structure": trial_mode,          # 'single' | 'n_trials' | 'trial_length' | 'id_column' | '3d'
        "trial_value": None if trial_value is None else int(trial_value),
        "task_columns": None if task_columns is None else [int(c) for c in task_columns],
        "participants": [{"name": p.name, "time_series_file": str(p.emg_path), "time_series_variable": p.emg_var,
                          "task_file": None if p.task_path is None else str(p.task_path),
                          "task_variable": p.task_var} for p in participants],
    }


def preprocessing_section(cfg, channels=None):
    d = _jsonable(cfg)
    d["channels"] = None if channels is None else list(channels)
    return d


def pid_section(cfg, task_names=None):
    d = _jsonable(cfg)
    d.pop("n_jobs", None)                       # unused
    if task_names is not None and cfg.task_columns is not None:
        d["task_names"] = [task_names[i] for i in cfg.task_columns if i < len(task_names)]
    return d


def nicf_section(cfg, features_source="functional_networks", feature_file=None, clinical_file=None,
                 clinical_column=None, clinical_sheet=None, clinical_id_column=None,
                 clinical_repeated_rows="mean", feature_rows=None):
    """``clinical_sheet``: Excel sheet; ``clinical_id_column``: rows matched to participants by this
    column (None: in row order); ``clinical_repeated_rows``: mean, median or agree for a participant
    on several rows; ``feature_rows``: dimensions of the activation coefficients along the rows (None:
    participants, the default matrix)."""
    d = _jsonable(cfg)
    d.update({"features_source": features_source, "feature_file": feature_file,
              "clinical_file": clinical_file, "clinical_column": clinical_column,
              "clinical_sheet": clinical_sheet, "clinical_id_column": clinical_id_column,
              "clinical_repeated_rows": clinical_repeated_rows, "feature_rows": feature_rows})
    return d


def build(data=None, preprocessing=None, functional_networks=None, nicf=None):
    from . import __version__
    return {"format": FORMAT, "format_version": FORMAT_VERSION, "toolbox_version": __version__,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "data": data, "preprocessing": preprocessing, "functional_networks": functional_networks,
            "nicf": nicf}


def write(path, settings):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(settings), indent=2), encoding="utf-8")
    return path


def read(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(d, dict) or d.get("format") not in (FORMAT, *OLD_FORMATS):
        raise ValueError(f"{Path(path).name} is not a Network-Information Toolbox (NIT) settings file")
    if int(d.get("format_version", 0)) > FORMAT_VERSION:
        raise ValueError(f"{Path(path).name} was written by a newer version of NIT; update the toolbox to read it")
    return d


# ---------------------------------------------------------------------------
# back to config objects
def preprocess_config(d):
    from .preprocessing.signals import Band, PreprocessConfig
    kw = _fields(PreprocessConfig, d)
    if "bands" in kw:
        kw["bands"] = [Band(**_fields(Band, b)) for b in kw["bands"]]
    return PreprocessConfig(**kw)


def pid_config(d):
    from .pipelines.common import PIDConfig
    kw = _fields(PIDConfig, d)
    for k in ("pair_types", "models"):
        if k in kw and kw[k] is not None:
            kw[k] = tuple(kw[k])
    if kw.get("features") is not None:
        kw["features"] = [tuple(f) for f in kw["features"]]
    if "rank_override" in kw:
        kw["rank_override"] = {k: tuple(v) if isinstance(v, list) else v for k, v in (kw["rank_override"] or {}).items()}
    return PIDConfig(**kw)


def nicf_config(d):
    from .nicf.run import NICFConfig
    return NICFConfig(**_fields(NICFConfig, d))
