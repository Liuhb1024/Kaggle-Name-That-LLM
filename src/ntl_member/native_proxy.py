"""A public V31-strength yardstick for member decisions. Evaluation only; never shipped.

V31 pools its blend with the native Qwen3-Embedding-8B expert at a 0.40 log share, its largest
single component. yuna5577 published that expert's five-fold out-of-fold scores on the official
training rows under CC0. Its author inferred the fold split and calibrated the scores with the
true prompt groups, so the yardstick is flattered and cannot stand in for V31 itself. The file
is pinned by size and SHA-256; rows and label columns must align with the official training
frame, and the argmax balanced accuracy must equal the preregistered value.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ntl_baseline.constants import LABELS, ContractError
from ntl_baseline.data import file_sha256

from .crj import balanced_accuracy
from .metrics import compare


def log_normalize(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def load_native(path: Path, frame: pd.DataFrame, pin: dict[str, Any]) -> np.ndarray:
    """Pinned native OOF as normalized log-probabilities in ``frame`` row order."""
    if not path.is_file() or path.stat().st_size != pin["bytes"]:
        raise ContractError("native proxy size differs from the pin")
    if file_sha256(path) != pin["sha256"]:
        raise ContractError("native proxy SHA-256 differs from the pin")
    table = pd.read_csv(path, dtype={"id": str})
    if list(table.columns) != ["id", *LABELS]:
        raise ContractError("native proxy columns must be id and the 18 labels in order")
    if not table.id.is_unique or set(table.id) != set(frame.id.astype(str)):
        raise ContractError("native proxy rows must match the official training rows")
    values = table.set_index("id").loc[frame.id.astype(str), list(LABELS)].to_numpy(float)
    if not np.isfinite(values).all():
        raise ContractError("native proxy has non-finite scores")
    lp = log_normalize(values)
    y = np.array([LABELS.index(label) for label in frame.label])
    if abs(balanced_accuracy(y, lp.argmax(1)) - pin["expected_balanced_accuracy"]) > 1e-9:
        raise ContractError("native proxy balanced accuracy differs from the preregistered value")
    return lp


def composite(native: np.ndarray, member: np.ndarray, native_share: float) -> np.ndarray:
    """V31-like stand-in: the native expert at V31's log share and the member for the rest."""
    native, member = np.asarray(native, np.float64), np.asarray(member, np.float64)
    if (
        native.shape != member.shape
        or native.ndim != 2
        or native.shape[1] != len(LABELS)
        or not np.isfinite(native).all()
        or not np.isfinite(member).all()
        or not 0 < native_share < 1
    ):
        raise ContractError("composite inputs must be aligned finite label matrices")
    return log_normalize(native_share * native + (1 - native_share) * member)


def member_diagnostics(
    native: np.ndarray,
    members: dict[str, np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
    native_share: float,
    shares: list[float],
    *,
    repeats: int,
) -> dict[str, Any]:
    """Composite balanced accuracy per member, small member shares on top of the native
    expert, and the paired D1 - D0 composite comparison when both members exist."""
    result: dict[str, Any] = {
        "native_balanced_accuracy": balanced_accuracy(y, native.argmax(1)),
        "members": {},
    }
    composites = {}
    for name, member in members.items():
        z = composite(native, member, native_share)
        composites[name] = z.argmax(1)
        result["members"][name] = {
            "composite_balanced_accuracy": balanced_accuracy(y, composites[name]),
            "composite_per_fold": {
                str(f): balanced_accuracy(y[folds == f], composites[name][folds == f])
                for f in np.unique(folds)
            },
            "native_plus_member": {
                str(w): compare(
                    y,
                    log_normalize((1 - w) * native + w * member).argmax(1),
                    native.argmax(1),
                    groups,
                    repeats,
                )
                for w in shares
            },
        }
    if {"D0", "D1"} <= set(composites):
        result["composite_D1_minus_D0"] = compare(
            y, composites["D1"], composites["D0"], groups, repeats
        )
    return result
