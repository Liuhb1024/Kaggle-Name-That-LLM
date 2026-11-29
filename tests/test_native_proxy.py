"""Pinned public native-expert OOF used only as a V31-strength yardstick. Synthetic data only."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from ntl_baseline.constants import LABELS, ContractError
from ntl_member import native_proxy

N = len(LABELS)


def frame(rows=36):
    y = np.arange(rows) % N
    return pd.DataFrame(
        {"id": [f"r{i:03d}" for i in range(rows)], "label": [LABELS[k] for k in y]}
    ), y


def write(path, ids, values):
    table = pd.DataFrame(values, columns=list(LABELS))
    table.insert(0, "id", ids)
    table.to_csv(path, index=False)
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def scores(y, correct):
    z = np.full((len(y), N), -4.0)
    z[np.arange(len(y)), (y + 1) % N] = -1.0
    z[np.flatnonzero(correct), y[correct]] = 0.0
    return z


def pinned(tmp_path, values=None, ids=None):
    official, y = frame()
    correct = np.arange(len(y)) % 3 != 0
    values = scores(y, correct) if values is None else values
    record = write(tmp_path / "native.csv", list(official.id) if ids is None else ids, values)
    expected = float(np.mean([(values.argmax(1)[y == k] == k).mean() for k in range(N)]))
    return official, y, {**record, "expected_balanced_accuracy": expected}


def test_native_loads_in_official_row_order_and_normalizes(tmp_path):
    official, y, pin = pinned(tmp_path)
    shuffled = pd.read_csv(tmp_path / "native.csv", dtype={"id": str}).sample(
        frac=1, random_state=4
    )
    pin |= write(tmp_path / "native.csv", list(shuffled.id), shuffled[list(LABELS)].to_numpy())
    lp = native_proxy.load_native(tmp_path / "native.csv", official, pin)
    assert lp.shape == (len(y), N) and np.allclose(np.exp(lp).sum(1), 1.0)
    assert np.array_equal(lp.argmax(1), scores(y, np.arange(len(y)) % 3 != 0).argmax(1))


def test_native_rejects_changed_bytes_or_a_wrong_score(tmp_path):
    official, _, pin = pinned(tmp_path)
    path = tmp_path / "native.csv"
    with pytest.raises(ContractError, match="SHA-256"):
        native_proxy.load_native(path, official, {**pin, "sha256": "0" * 64})
    with pytest.raises(ContractError, match="balanced accuracy"):
        native_proxy.load_native(path, official, {**pin, "expected_balanced_accuracy": 0.5})


@pytest.mark.parametrize("problem", ["missing", "duplicate", "nonfinite"])
def test_native_rejects_misaligned_or_nonfinite_rows(tmp_path, problem):
    official, y = frame()
    values = scores(y, np.ones(len(y), bool))
    ids = list(official.id)
    if problem == "missing":
        ids[0] = "unknown"
    elif problem == "duplicate":
        ids[1] = ids[0]
    else:
        values[2, 3] = np.nan
    record = write(tmp_path / "native.csv", ids, values)
    with pytest.raises(ContractError):
        native_proxy.load_native(
            tmp_path / "native.csv", official, {**record, "expected_balanced_accuracy": 1.0}
        )


def test_native_rejects_reordered_label_columns(tmp_path):
    official, y = frame()
    table = pd.DataFrame(scores(y, np.ones(len(y), bool)), columns=list(reversed(LABELS)))
    table.insert(0, "id", list(official.id))
    table.to_csv(tmp_path / "native.csv", index=False)
    data = (tmp_path / "native.csv").read_bytes()
    pin = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    with pytest.raises(ContractError, match="columns"):
        native_proxy.load_native(
            tmp_path / "native.csv", official, {**pin, "expected_balanced_accuracy": 1.0}
        )


def test_composite_is_a_normalized_log_linear_pool():
    a = native_proxy.log_normalize(np.array([[0.0, 1.0] + [-5.0] * (N - 2)]))
    b = native_proxy.log_normalize(np.array([[2.0, 0.0] + [-5.0] * (N - 2)]))
    z = native_proxy.composite(a, b, 0.4)
    assert np.allclose(np.exp(z).sum(1), 1.0)
    assert np.allclose(z, native_proxy.log_normalize(0.4 * a + 0.6 * b))
    with pytest.raises(ContractError):
        native_proxy.composite(a, b[:, :-1], 0.4)
    with pytest.raises(ContractError):
        native_proxy.composite(a, b, 1.0)


def test_member_diagnostics_report_composites_and_small_shares():
    _, y = frame(72)
    groups = np.arange(len(y)) // N
    folds = groups % 5
    native = native_proxy.log_normalize(scores(y, np.arange(len(y)) % 2 == 0))
    sure = np.full((len(y), N), -6.0)
    sure[np.arange(len(y)), y] = 0.0
    good = native_proxy.log_normalize(sure)
    out = native_proxy.member_diagnostics(
        native, {"D0": native, "D1": good}, y, groups, folds, 0.4, [0.1, 0.3], repeats=50
    )
    assert set(out) == {"native_balanced_accuracy", "members", "composite_D1_minus_D0"}
    assert (
        out["members"]["D1"]["composite_balanced_accuracy"]
        > out["members"]["D0"]["composite_balanced_accuracy"]
    )
    assert set(out["members"]["D1"]["native_plus_member"]) == {"0.1", "0.3"}
    assert out["composite_D1_minus_D0"]["delta"] > 0
    only = native_proxy.member_diagnostics(
        native, {"D0": good}, y, groups, folds, 0.4, [0.1], repeats=20
    )
    assert "composite_D1_minus_D0" not in only
