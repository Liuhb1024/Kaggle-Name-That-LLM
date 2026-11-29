"""Public projections for opus085 stay aggregate: no text, no ids, no local paths."""

import json

import pytest

from ntl_baseline.constants import LABELS, ContractError
from ntl_member import crj_report


def tables():
    return {
        "rows_by_class": dict.fromkeys(LABELS, 0) | {"claude-fable-5": 2},
        "by_class_source_tier": {"claude-fable-5": {"owner/data": {"A": 2}}},
        "independent_prompts": 1,
        "cells_added_to_reference_prompts": 1,
        "cross_label_pairs_created": 3,
        "quarantine_potential_by_class": dict.fromkeys(LABELS, 0),
        "rule_counts": {"passed_rules": 2, "inherits_d0:F7": 1},
        "gemini_service_windows": {"after_cutoff": {"excluded": 1}},
        "typography_audit_only": {"claude-fable-5": {"em_dash": 0.5}},
        "gaps": {
            "zero_net_new_classes": 17,
            "classes": [x for x in LABELS if x != "claude-fable-5"],
        },
    }


def projection():
    record = {
        "version": 2,
        "accepted_rows": 2,
        "license": "CC0: Public Domain",
        "attribution": "https://www.kaggle.com/datasets/owner/data/versions/2",
        "requested_to_served": {"qwen/qwen3.8-max-0902 -> qwen/qwen3.8-max-0902": 2},
    }
    return {
        "candidates.json": {"owner/data": record | {"decision": "audit"}},
        "accepted.json": {"owner/data": record},
        "net_new.json": tables(),
    }


def test_data_audit_round_trip_and_markdown_check(tmp_path):
    target = tmp_path / "opus085-data-audit"
    crj_report.publish_data_audit(target, projection())
    for path in target.iterdir():
        crj_report.check_file(path)
    crj_report.publish_data_audit(target, projection())  # identical content is idempotent
    changed = projection()
    changed["net_new.json"]["independent_prompts"] = 2
    with pytest.raises(ContractError, match="history"):
        crj_report.publish_data_audit(target, changed)
    (target / "summary.md").write_text("# edited\n")
    with pytest.raises(ContractError, match="markdown"):
        crj_report.check_file(target / "summary.md")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p["net_new.json"].__setitem__("text", "a leaked passage"),
        lambda p: p["accepted.json"]["owner/data"].__setitem__("prompt_id", "abcd"),
        lambda p: p["accepted.json"]["owner/data"].__setitem__("where", "/Users/me/run"),
        lambda p: p["accepted.json"]["owner/data"].__setitem__("where", "/opt/data/run"),
        lambda p: p["accepted.json"]["owner/data"].__setitem__("note", "line\nbreak"),
        lambda p: p["net_new.json"]["rows_by_class"].__setitem__("claude-fable-5", -1),
        lambda p: p["net_new.json"]["by_class_source_tier"]["claude-fable-5"][
            "owner/data"
        ].__setitem__("Z", 1),
        lambda p: p["net_new.json"].__setitem__("independent_prompts", float("nan")),
    ],
)
def test_data_audit_rejects_row_level_or_unsafe_fields(tmp_path, mutate):
    payload = projection()
    mutate(payload)
    with pytest.raises(ContractError):
        crj_report.publish_data_audit(tmp_path / "opus085-data-audit", payload)
    assert not (tmp_path / "opus085-data-audit").exists()


def test_crj_summary_requires_known_gates_and_commits(tmp_path):
    summary = {
        "commit": "a" * 40,
        "a1_commit": "b" * 40,
        "config_sha256": "c" * 64,
        "fold_sha256": "d" * 64,
        "arms": {"D0M0": {"balanced_accuracy": 0.58}, "D0M1": {"balanced_accuracy": 0.59}},
        "crj": {"fixed": 3, "broken": 1},
        "proxy": {
            "source": "yuna5577/ntl-reference-lm-likelihood-features v1 (CC0 1.0)",
            "caveat": "folds inferred and scores calibrated with true prompt groups",
            "native_balanced_accuracy": 0.68,
            "members": {"D0": {"composite_balanced_accuracy": 0.66}},
        },
        "decision": "submit_after_c1_scores",
        "gates": {"crj": "pass", "d1": "not_run", "d1_composite": "not_run"},
        "resources": {},
        "versions": {"python": "3.12.3"},
    }
    rules = {"format": "ntl-crj-rules-v1", "labels": list(LABELS), "rules": []}
    target = tmp_path / "opus085-crj-v1"
    crj_report.publish_crj(target, {"summary.json": summary, "crj_rules.json": rules})
    for path in target.iterdir():
        crj_report.check_file(path)
    assert "native composite" in (target / "summary.md").read_text()
    bad = json.loads(json.dumps(summary))
    bad["gates"]["crj"] = "maybe"
    with pytest.raises(ContractError):
        crj_report.validate_crj("summary.json", bad)
    bad = json.loads(json.dumps(summary))
    bad["commit"] = "short"
    with pytest.raises(ContractError):
        crj_report.validate_crj("summary.json", bad)
    for broken in ({}, {"native_balanced_accuracy": 0.68}, {**summary["proxy"], "caveat": ""}):
        bad = json.loads(json.dumps(summary)) | {"proxy": broken}
        with pytest.raises(ContractError):
            crj_report.validate_crj("summary.json", bad)
    bad = {k: v for k, v in summary.items() if k != "proxy"}
    with pytest.raises(ContractError):
        crj_report.validate_crj("summary.json", bad)
