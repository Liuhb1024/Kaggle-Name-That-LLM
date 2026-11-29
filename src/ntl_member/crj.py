"""Pair-gated confusion re-judging (CRJ) with an independent, pool-only evidence model.

A directional rule ``source -> target`` may move a decision from ``source`` to ``target``
only when the base ranks exactly these two classes first, the evidence model prefers
``target`` by at least ``threshold`` log units, the V31 typography invariants still allow
``target`` and the row is not protected. Rules are learned from official prompt folds:
registration needs a Wilson lower bound on the evidence model's pairwise precision and a net
gain on the base decisions of the training folds. Excluded families never take part.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ntl_baseline.constants import LABELS, ContractError

from .metrics import _counts, _resample

FORMAT = "ntl-crj-rules-v1"
SPACED_ALLOWED = ("claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash")


@dataclass(frozen=True, order=True)
class Rule:
    source: str
    target: str
    threshold: float


def family(label: str) -> str:
    return label.split("-")[0]


# typography_allows and apply_rules are embedded verbatim into the Kaggle notebook.
def typography_allows(text: str, label: str) -> bool:
    """The final V31 typography invariants, applied to a proposed label."""
    if " — " in text and label not in SPACED_ALLOWED:
        return False
    if "’" in text and (label.startswith("claude-") or label.startswith("glm-")):
        return False
    if "—" in text and label.startswith("gemini-"):
        return False
    return True


def apply_rules(
    pred: np.ndarray,
    base: np.ndarray,
    evidence: np.ndarray,
    texts: list,
    rules: list,
    *,
    protected: np.ndarray | None = None,
    max_fraction: float | None = None,
    labels: tuple = LABELS,
) -> tuple:
    """Return (new predictions, fired mask, status). Inputs are validated before any change."""
    pred = np.asarray(pred)
    base = np.asarray(base, dtype=np.float64)
    evidence = np.asarray(evidence, dtype=np.float64)
    n, k = len(pred), len(labels)
    if (
        n == 0
        or base.shape != (n, k)
        or evidence.shape != (n, k)
        or len(texts) != n
        or not np.isfinite(base).all()
        or not np.isfinite(evidence).all()
        or pred.dtype.kind not in "iu"
        or ((pred < 0) | (pred >= k)).any()
    ):
        raise ContractError("re-judge inputs must be aligned, finite and indexed by label")
    protected = np.zeros(n, dtype=bool) if protected is None else np.asarray(protected, bool)
    if protected.shape != (n,):
        raise ContractError("protected mask must have one entry per row")
    fired = np.zeros(n, dtype=bool)
    new = pred.copy()
    if not rules:
        return new, fired, "no_rules"
    order = np.argsort(-base, axis=1, kind="stable")[:, :2]
    index = {label: i for i, label in enumerate(labels)}
    for rule in rules:
        a, b = index[rule.source], index[rule.target]
        top = ((order[:, 0] == a) & (order[:, 1] == b)) | ((order[:, 0] == b) & (order[:, 1] == a))
        candidate = top & (pred == a) & ~protected & ~fired
        candidate &= evidence[:, b] - evidence[:, a] >= rule.threshold
        for row in np.flatnonzero(candidate):
            if typography_allows(texts[row], rule.target):
                fired[row] = True
                new[row] = b
    if max_fraction is not None and fired.sum() > max_fraction * n:
        return pred.copy(), np.zeros(n, dtype=bool), "disabled_cap"
    return new, fired, "applied"


def wilson_lower(successes: int, total: int, z: float) -> float:
    if total == 0:
        return 0.0
    p = successes / total
    denominator = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (centre - margin) / denominator


def _validate(base: np.ndarray, evidence: np.ndarray, y: np.ndarray, texts: list[str]) -> None:
    n = len(y)
    if (
        base.shape != (n, len(LABELS))
        or evidence.shape != base.shape
        or len(texts) != n
        or not np.isfinite(base).all()
        or not np.isfinite(evidence).all()
        or ((y < 0) | (y >= len(LABELS))).any()
    ):
        raise ContractError("re-judge training inputs must be aligned and finite")


def fit_rules(
    base: np.ndarray,
    evidence: np.ndarray,
    y: np.ndarray,
    rows: np.ndarray,
    texts: list[str],
    cfg: dict[str, Any],
) -> list[Rule]:
    """Register directions using only ``rows``. The result does not depend on row order."""
    _validate(base, evidence, y, texts)
    rows = np.asarray(rows)
    if rows.dtype == bool:
        rows = np.flatnonzero(rows)
    b, e, t = base[rows], evidence[rows], y[rows]
    order = np.argsort(-b, axis=1, kind="stable")[:, :2]
    excluded = set(cfg["excluded_families"])
    rules = []
    for target in range(len(LABELS)):
        if family(LABELS[target]) in excluded:
            continue
        allowed = np.array([typography_allows(texts[i], LABELS[target]) for i in rows], bool)
        for source in range(len(LABELS)):
            if source == target or family(LABELS[source]) in excluded:
                continue
            contention = (order[:, 0] == source) & (order[:, 1] == target)
            if int((contention & (t == target)).sum()) < cfg["min_support"]:
                continue
            pair = np.isin(t, (source, target))
            margin = e[:, target] - e[:, source]
            for threshold in sorted(float(v) for v in cfg["thresholds"]):
                says = margin >= threshold
                hits = int((says & pair & (t == target)).sum())
                precision = wilson_lower(hits, int((says & pair).sum()), cfg["wilson_z"])
                fire = contention & says & allowed
                net = int((fire & (t == target)).sum()) - int((fire & (t == source)).sum())
                if precision >= cfg["precision_lcb"] and net >= cfg["min_net_fixes"]:
                    rules.append(Rule(LABELS[source], LABELS[target], threshold))
                    break
    return sorted(rules)


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    present = np.unique(y)
    return float(np.mean([(pred[y == k] == k).mean() for k in present]))


def paired_bootstrap(
    y: np.ndarray, new: np.ndarray, old: np.ndarray, groups: np.ndarray, repeats: int
) -> dict[str, Any]:
    """Prompt-clustered bootstrap of BA(new) - BA(old) over the labels present in ``y``."""
    total, left = _counts(y, new, groups)
    _, right = _counts(y, old, groups)
    present = total.sum(0) > 0
    draws = _resample(total[:, present], (left - right)[:, present], repeats)
    valid = draws[np.isfinite(draws).all(axis=1)].mean(axis=1)
    if not len(valid):
        raise ContractError("no valid prompt bootstrap replicates")
    return {
        "delta": balanced_accuracy(y, new) - balanced_accuracy(y, old),
        "ci95": np.quantile(valid, [0.025, 0.975]).tolist(),
        "fraction_positive": float((valid > 0).mean()),
        "valid_replicates": int(len(valid)),
    }


def nested_evaluation(
    base: np.ndarray,
    evidence: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    groups: np.ndarray,
    texts: list[str],
    cfg: dict[str, Any],
    *,
    repeats: int,
) -> dict[str, Any]:
    """Fit on four prompt folds, apply on the fifth. The fifth fold never enters its own fit."""
    _validate(base, evidence, y, texts)
    old = base.argmax(1)
    new = old.copy()
    per_fold: dict[str, list[dict[str, Any]]] = {}
    statuses: dict[str, str] = {}
    for fold in np.unique(folds):
        held = np.flatnonzero(folds == fold)
        rules = fit_rules(base, evidence, y, np.flatnonzero(folds != fold), texts, cfg)
        per_fold[str(fold)] = [vars(r) | {} for r in rules]
        new[held], _, statuses[str(fold)] = apply_rules(
            old[held],
            base[held],
            evidence[held],
            [texts[i] for i in held],
            rules,
            max_fraction=cfg["max_change_fraction"],
        )
    changed = new != old
    recall_delta = {
        LABELS[k]: float((new[y == k] == k).mean() - (old[y == k] == k).mean())
        for k in np.unique(y)
    }
    return {
        "predictions": new,
        "rules_per_fold": per_fold,
        "status_per_fold": statuses,
        "counts": {
            "changed": int(changed.sum()),
            "fixed": int((changed & (new == y)).sum()),
            "broken": int((changed & (old == y)).sum()),
            "neutral": int((changed & (new != y) & (old != y)).sum()),
        },
        "ba_before": balanced_accuracy(y, old),
        "ba_after": balanced_accuracy(y, new),
        "per_fold_before": {
            str(f): balanced_accuracy(y[folds == f], old[folds == f]) for f in np.unique(folds)
        },
        "per_fold_after": {
            str(f): balanced_accuracy(y[folds == f], new[folds == f]) for f in np.unique(folds)
        },
        "recall_delta": recall_delta,
        "comparison": paired_bootstrap(y, new, old, groups, repeats),
    }


def rules_document(rules: list[Rule], cfg: dict[str, Any], provenance: dict[str, str]) -> dict:
    return {
        "format": FORMAT,
        "labels": list(LABELS),
        "excluded_families": sorted(cfg["excluded_families"]),
        "max_change_fraction": float(cfg["max_change_fraction"]),
        "rules": [
            {"source": r.source, "target": r.target, "threshold": r.threshold} for r in rules
        ],
        "provenance": dict(provenance),
    }


def load_rules(document: Any, cfg: dict[str, Any]) -> list[Rule]:
    if (
        not isinstance(document, dict)
        or document.get("format") != FORMAT
        or document.get("labels") != list(LABELS)
        or not isinstance(document.get("rules"), list)
    ):
        raise ContractError("unexpected re-judge rule document")
    excluded = set(cfg["excluded_families"])
    rules = []
    for item in document["rules"]:
        if not isinstance(item, dict) or set(item) != {"source", "target", "threshold"}:
            raise ContractError("unexpected re-judge rule fields")
        source, target, threshold = item["source"], item["target"], item["threshold"]
        if (
            source not in LABELS
            or target not in LABELS
            or source == target
            or family(source) in excluded
            or family(target) in excluded
            or type(threshold) not in (int, float)
            or not math.isfinite(threshold)
        ):
            raise ContractError("invalid re-judge rule")
        rules.append(Rule(source, target, float(threshold)))
    if len({(r.source, r.target) for r in rules}) != len(rules):
        raise ContractError("duplicate re-judge rule")
    return sorted(rules)
