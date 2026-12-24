"""Activation coefficients shaped for feature selection and clustering.

The activation coefficients of every factorised model form a tensor (participant [x trial] x task
x [band i x band j] x [combination] x module, or temporal x spatial module for space-by-time; see
export.component_tensors). Here the user chooses which of those dimensions run along the rows; the
others are flattened into the columns. Columns of different models are placed side by side.
Columns (and rows) that hold no estimate anywhere (e.g. a band pair or combination not computed,
a trial a recording does not have) are dropped; remaining gaps are 0, as in the default matrix.
"""
from __future__ import annotations

from itertools import product

import numpy as np

MODULE_AXES = ("module", "temporal module", "spatial module")


def default_rows(res):
    """Rows of the default matrix: participants (and trials in a one-network-per-trial analysis)."""
    return ["participant", "trial"] if getattr(res, "trial_of", None) else ["participant"]


def available_axes(res, models=None):
    """Dimensions of the activation coefficients shared by the chosen models, in tensor order."""
    from ..export import component_tensors
    _, axes = component_tensors(res, models, W=False)
    out = None
    for k, ax in axes.items():
        names = [a for a, _ in ax]
        out = names if out is None else [a for a in out if a in names]
    return out or []


def _labels(axes_labels):
    return ["|".join(str(x) for x in combo) for combo in product(*axes_labels)] if axes_labels else [""]


def shape_features(res, rows, models=None):
    """(F, feature names, row names, row participants) with the dimensions ``rows`` along the rows.

    row participants: the participant (recording) of every row when 'participant' is a row
    dimension, else None.
    """
    from ..export import component_tensors
    rows = list(rows)
    if not rows:
        raise ValueError("Choose at least one dimension for the rows.")
    arrays, axes = component_tensors(res, models, W=False)
    keys = [k[:-2] for k in arrays if k.endswith("_H")]
    if not keys:
        raise ValueError("The functional network analysis has no activation coefficients (dimensionality "
                         "reduction was off).")
    blocks, cols, row_names, row_part = [], [], None, None
    for key in keys:
        H, ax = arrays[f"{key}_H"], axes[f"{key}_H"]
        names = [a for a, _ in ax]
        missing = [r for r in rows if r not in names]
        if missing:
            raise ValueError(f"{key} has no dimension {', '.join(missing)}.")
        ri = [names.index(r) for r in rows]
        ci = [i for i in range(len(names)) if i not in ri]
        # module labels along the rows must agree between models: use their number
        rlab = [[f"module {i + 1}" for i in range(len(ax[i][1]))] if names[i] in MODULE_AXES else ax[i][1]
                for i in ri]
        rn = _labels(rlab)
        if row_names is None:
            row_names = rn
            if "participant" in rows:
                pi = rows.index("participant")
                row_part = [str(c[pi]) for c in product(*rlab)]
        elif rn != row_names:
            raise ValueError("The chosen models have different numbers of modules, so 'module' cannot be a row "
                             "dimension for all of them. Choose one model, or keep modules in the columns.")
        M = H.transpose(ri + ci).reshape(len(rn), -1)
        cn = _labels([ax[i][1] for i in ci])
        if not any(names[i] in MODULE_AXES for i in ci):        # model name not in the labels yet
            cn = [f"{key}|{c}" if c else key for c in cn]
        blocks.append(M)
        cols += cn
    F = np.hstack(blocks)
    has = np.isfinite(F)
    keep_c, keep_r = has.any(axis=0), has.any(axis=1)
    F = np.where(has, F, 0.0)[np.ix_(keep_r, keep_c)]
    cols = [c for c, k in zip(cols, keep_c) if k]
    row_names = [r for r, k in zip(row_names, keep_r) if k]
    if row_part is not None:
        row_part = [r for r, k in zip(row_part, keep_r) if k]
    return F, cols, row_names, row_part
