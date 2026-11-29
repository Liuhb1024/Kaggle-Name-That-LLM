"""Synthetic checks for the pair-gated confusion re-judger. No competition text."""

import json

import numpy as np
import pytest

from ntl_baseline.constants import LABELS, ContractError
from ntl_member import crj

N = len(LABELS)
A, B = LABELS.index("gpt-5.6-sol"), LABELS.index("gpt-5.6-terra")
C, D = LABELS.index("claude-fable-5"), LABELS.index("claude-opus-5")
G1, G2 = LABELS.index("glm-5.3"), LABELS.index("glm-5.3-flash")
CFG = {
    "excluded_families": ["glm"],
    "min_support": 3,
    "thresholds": [0.0, 1.0, 2.0],
    "precision_lcb": 0.6,
    "wilson_z": 1.0,
    "min_net_fixes": 2,
    "max_change_fraction": 0.5,
}


def logp(top1, top2, gap=1.0):
    z = np.full(N, -8.0)
    z[top2] = -1.0 - gap
    z[top1] = -1.0
    return z - np.log(np.exp(z).sum())


def scenario(seed=0, rows_per_fold=20):
    """Base predicts A over B. Evidence prefers B only on rows whose true label is B."""
    rng = np.random.default_rng(seed)
    base, evid, y, folds = [], [], [], []
    for fold in range(5):
        for i in range(rows_per_fold):
            truth = B if i % 2 else A
            base.append(logp(A, B))
            e = np.full(N, -5.0)
            e[truth] = -0.1
            e[A if truth == B else B] = -3.0
            evid.append(e + rng.normal(0, 0.01, N))
            y.append(truth)
            folds.append(fold)
    return np.array(base), np.array(evid), np.array(y), np.array(folds)


def test_typography_mirrors_v31_final_invariants():
    assert not crj.typography_allows("a spaced — dash", "claude-fable-5")
    assert crj.typography_allows("a spaced — dash", "claude-opus-5")
    assert not crj.typography_allows("it’s curly", "claude-opus-5")
    assert not crj.typography_allows("it’s curly", "glm-5.3")
    assert crj.typography_allows("it’s curly", "gpt-5.5")
    assert not crj.typography_allows("an em—dash", "gemini-3.8-flash")
    assert crj.typography_allows("plain text", "gemini-3.8-flash")


def test_wilson_lower_bound_known_values():
    assert crj.wilson_lower(0, 0, 1.96) == 0.0
    assert crj.wilson_lower(16, 16, 1.96) == pytest.approx(0.8064, abs=1e-3)
    assert crj.wilson_lower(12, 12, 1.96) < 0.8


def test_fit_registers_only_a_reliable_direction():
    base, evid, y, _ = scenario()
    texts = ["plain"] * len(y)
    rules = crj.fit_rules(base, evid, y, np.arange(len(y)), texts, CFG)
    assert [(r.source, r.target) for r in rules] == [("gpt-5.6-sol", "gpt-5.6-terra")]
    shuffled = np.random.default_rng(1).permutation(len(y))
    again = crj.fit_rules(
        base[shuffled], evid[shuffled], y[shuffled], np.arange(len(y)), texts, CFG
    )
    assert again == rules


def test_unreliable_evidence_and_excluded_families_do_not_register():
    base, evid, y, _ = scenario()
    noisy = np.flip(evid, axis=0).copy()
    texts = ["plain"] * len(y)
    assert crj.fit_rules(base, noisy, y, np.arange(len(y)), texts, CFG) == []
    glm_base = np.array([logp(G1, G2)] * len(y))
    glm_y = np.where(y == B, G2, G1)
    glm_e = np.full_like(evid, -5.0)
    glm_e[np.arange(len(y)), glm_y] = -0.1
    assert crj.fit_rules(glm_base, glm_e, glm_y, np.arange(len(y)), texts, CFG) == []


def test_apply_fires_only_on_registered_top_two_with_guards():
    rule = crj.Rule("claude-opus-5", "claude-fable-5", 1.0)
    base = np.array([logp(D, C), logp(D, C), logp(D, A), logp(D, C), logp(D, C)])
    evid = np.full((5, N), -5.0)
    evid[:, C] = 0.0
    evid[1, C] = -4.5  # below threshold
    texts = ["plain", "plain", "plain", "spaced — dash", "plain"]
    protected = np.array([False, False, False, False, True])
    pred = base.argmax(1)
    new, fired, status = crj.apply_rules(
        pred, base, evid, texts, [rule], protected=protected, max_fraction=1.0
    )
    assert fired.tolist() == [True, False, False, False, False]
    assert new.tolist() == [C, D, D, D, D] and status == "applied"
    same, fired, status = crj.apply_rules(pred, base, evid, texts, [rule], max_fraction=0.1)
    assert status == "disabled_cap" and np.array_equal(same, pred) and not fired.any()
    ident, fired, status = crj.apply_rules(pred, base, evid, texts, [], max_fraction=1.0)
    assert status == "no_rules" and np.array_equal(ident, pred)


@pytest.mark.parametrize(
    "bad",
    [
        lambda b, e: (b[:-1], e),
        lambda b, e: (b, np.where(np.arange(N) == 0, np.nan, e)),
        lambda b, e: (b[:, :-1], e[:, :-1]),
    ],
)
def test_apply_rejects_misaligned_or_nonfinite_inputs(bad):
    base, evid, _, _ = scenario()
    b, e = bad(base, evid)
    with pytest.raises(ContractError):
        crj.apply_rules(base.argmax(1), b, e, ["plain"] * len(base), [], max_fraction=1.0)


def test_nested_evaluation_never_uses_the_held_out_fold():
    base, evid, y, folds = scenario()
    # Evidence is informative only inside fold 3 and silent elsewhere (margin below 0).
    # A fit that saw fold 3 would register the direction; fold 3's own fit must not.
    leak = evid.copy()
    silent = folds != 3
    leak[silent, A], leak[silent, B] = -1.0, -2.0
    groups = folds * 100 + np.arange(len(y)) // 4
    texts = ["plain"] * len(y)
    result = crj.nested_evaluation(base, leak, y, folds, groups, texts, CFG, repeats=50)
    assert result["rules_per_fold"]["3"] == []
    assert all(result["rules_per_fold"][str(k)] for k in (0, 1, 2, 4))
    counts = result["counts"]
    assert counts["fixed"] - counts["broken"] == int(
        (result["predictions"] == y).sum() - (base.argmax(1) == y).sum()
    )


def test_weak_evidence_with_positive_net_still_needs_the_precision_bound():
    base = np.array([logp(A, B)] * 40)
    y = np.array([B] * 20 + [A] * 20)
    evid = np.full((40, N), -5.0)
    says_b = np.r_[np.arange(12), 20 + np.arange(8)]  # 12 fixes, 8 breaks: net +4
    evid[:, A], evid[:, B] = -1.0, -2.0
    evid[says_b, B] = 0.0
    texts = ["plain"] * 40
    assert crj.fit_rules(base, evid, y, np.arange(40), texts, CFG) == []


def test_nested_evaluation_reports_fixes_breaks_and_classes():
    base, evid, y, folds = scenario()
    groups = np.arange(len(y)) // 6  # incomplete prompt groups with two labels only
    result = crj.nested_evaluation(
        base, evid, y, folds, groups, ["plain"] * len(y), CFG, repeats=50
    )
    assert result["counts"]["fixed"] == 50 and result["counts"]["broken"] == 0
    assert result["ba_after"] > result["ba_before"]
    assert result["recall_delta"]["gpt-5.6-terra"] == pytest.approx(1.0)
    assert set(result["per_fold_after"]) == {"0", "1", "2", "3", "4"}
    assert result["comparison"]["fraction_positive"] == 1.0


def test_rules_document_round_trip_and_validation():
    rules = [crj.Rule("gpt-5.6-sol", "gpt-5.6-terra", 1.5)]
    doc = crj.rules_document(rules, CFG, {"git_commit": "a" * 40})
    assert crj.load_rules(json.loads(json.dumps(doc)), CFG) == rules
    for broken in (
        {**doc, "rules": [{"source": "glm-5.3", "target": "glm-5.3-flash", "threshold": 1.0}]},
        {**doc, "rules": [{"source": "gpt-5.5", "target": "unknown", "threshold": 1.0}]},
        {**doc, "rules": [{"source": "gpt-5.5", "target": "gpt-5.5", "threshold": 1.0}]},
        {**doc, "rules": [{"source": "gpt-5.5", "target": "gpt-6-astra", "threshold": "x"}]},
        {**doc, "rules": doc["rules"] * 2},
        {**doc, "labels": list(reversed(LABELS))},
    ):
        with pytest.raises(ContractError):
            crj.load_rules(broken, CFG)
