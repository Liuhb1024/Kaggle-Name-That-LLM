"""Whitelisted public projections for the extra-source audit and the CRJ candidate."""

import json
import math
import re
import tempfile
from pathlib import Path
from typing import Any

from ntl_baseline.artifacts import directory_hashes
from ntl_baseline.constants import LABELS, ContractError

FORBIDDEN_KEYS = {
    "text",
    "texts",
    "id",
    "ids",
    "prompt_id",
    "prompt_canon",
    "prompt_group",
    "row_key",
}
SAFE = re.compile(r"[A-Za-z0-9 _.,:;()/<>@+=#&'*-]{0,200}")
DATA_AUDIT = ("candidates.json", "accepted.json", "net_new.json")
CRJ_REPORT = ("summary.json", "crj_rules.json", "data_audit_net_new.json", "package_manifest.json")
GATE_VALUES = {"pass", "warning", "fail", "not_run"}


def check_safe(value: Any, depth: int = 0) -> None:
    """Aggregates only: bounded strings, finite numbers, no row fields and no local paths."""
    if depth > 8:
        raise ContractError("public report nesting is too deep")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or key in FORBIDDEN_KEYS or not SAFE.fullmatch(key):
                raise ContractError("unexpected public report key")
            check_safe(key, depth + 1)
            check_safe(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            check_safe(item, depth + 1)
    elif isinstance(value, str):
        if (
            not SAFE.fullmatch(value)
            or value.startswith(("/", "~", "."))
            or re.search(r"(?:^|\s)/(?:Users|home|root|tmp|kaggle|private|var)\b", value)
        ):
            raise ContractError("unsafe public report string")
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, int | float):
        if not math.isfinite(value):
            raise ContractError("non-finite public report number")
    else:
        raise ContractError("unsupported public report value")


def _counts(value: Any, keys: set[str] | None = None) -> None:
    if not isinstance(value, dict) or (keys is not None and set(value) != keys):
        raise ContractError("unexpected public counts")
    for n in value.values():
        if type(n) is not int or n < 0:
            raise ContractError("public counts must be nonnegative integers")


def validate_data_audit(name: str, value: Any) -> None:
    check_safe(value)
    if name == "net_new.json":
        required = {
            "rows_by_class",
            "by_class_source_tier",
            "independent_prompts",
            "cells_added_to_reference_prompts",
            "cross_label_pairs_created",
            "quarantine_potential_by_class",
            "rule_counts",
            "gemini_service_windows",
            "typography_audit_only",
            "gaps",
        }
        if not isinstance(value, dict) or set(value) != required:
            raise ContractError("unexpected net-new report fields")
        _counts(value["rows_by_class"], set(LABELS))
        _counts(value["quarantine_potential_by_class"], set(LABELS))
        _counts(value["rule_counts"])
        for label, per_source in value["by_class_source_tier"].items():
            if label not in LABELS:
                raise ContractError("unknown label in net-new table")
            for tiers in per_source.values():
                _counts(tiers)
                if not set(tiers) <= {"A", "B", "C"}:
                    raise ContractError("unknown tier in net-new table")
    elif name in ("candidates.json", "accepted.json"):
        if not isinstance(value, dict):
            raise ContractError("expected a source mapping")
        for ref in value:
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9_-]*", ref):
                raise ContractError("invalid dataset handle in public list")
    else:
        raise ContractError("unrecognized data audit report")


def data_audit_markdown(accepted: dict[str, Any], net_new: dict[str, Any]) -> str:
    rows = net_new["rows_by_class"]
    lines = [
        "# opus085 extra-source audit",
        "",
        "Rows are net-new only after the locked A1 rules, lineage inheritance, exact and",
        "near-duplicate removal against the locked pool, and official-prompt exclusion.",
        "Upstream authors selected prompts and rows with official-data statistics; treat any",
        "gain as subject to that selection bias.",
        "",
        f"- net-new rows: {sum(rows.values())}",
        f"- independent prompts: {net_new['independent_prompts']}",
        f"- cells added to reference prompts: {net_new['cells_added_to_reference_prompts']}",
        f"- classes without net-new rows: {net_new['gaps']['zero_net_new_classes']}",
        "",
        "| class | net-new | quarantined potential |",
        "|---|---:|---:|",
    ]
    potential = net_new["quarantine_potential_by_class"]
    lines += [f"| {label} | {rows[label]} | {potential[label]} |" for label in LABELS]
    lines += ["", "## Contributing sources", ""]
    lines += [f"- {ref}: {rec['accepted_rows']}" for ref, rec in sorted(accepted.items())] or [
        "- none"
    ]
    return "\n".join(lines) + "\n"


def _install(directory: Path, files: dict[str, str]) -> None:
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staging = Path(tmp) / directory.name
        staging.mkdir()
        for name, payload in files.items():
            (staging / name).write_text(payload, encoding="utf-8")
        if directory.exists():
            if directory_hashes(staging) != directory_hashes(directory):
                raise ContractError("a different public report already exists; keep the history")
            return
        staging.rename(directory)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def publish_data_audit(directory: Path, projection: dict[str, Any]) -> None:
    for name in DATA_AUDIT:
        validate_data_audit(name, projection[name])
    directory.parent.mkdir(parents=True, exist_ok=True)
    files = {name: _json(projection[name]) for name in DATA_AUDIT}
    files["summary.md"] = data_audit_markdown(
        projection["accepted.json"], projection["net_new.json"]
    )
    _install(directory, files)


def validate_crj(name: str, value: Any) -> None:
    check_safe(value)
    if name == "summary.json":
        required = {
            "commit",
            "a1_commit",
            "config_sha256",
            "fold_sha256",
            "arms",
            "crj",
            "proxy",
            "decision",
            "gates",
            "resources",
            "versions",
        }
        if not isinstance(value, dict) or set(value) != required:
            raise ContractError("unexpected CRJ summary fields")
        if not re.fullmatch(r"[0-9a-f]{40}", str(value["commit"])) or not re.fullmatch(
            r"[0-9a-f]{40}", str(value["a1_commit"])
        ):
            raise ContractError("invalid commit in CRJ summary")
        if any(v not in GATE_VALUES for v in value["gates"].values()):
            raise ContractError("unknown CRJ gate value")
        proxy = value["proxy"]
        if (
            not isinstance(proxy, dict)
            or not {"source", "caveat", "native_balanced_accuracy", "members"} <= set(proxy)
            or not proxy["source"]
            or not proxy["caveat"]
            or not isinstance(proxy["members"], dict)
            or not isinstance(proxy["native_balanced_accuracy"], float)
        ):
            raise ContractError("the native yardstick needs its source, caveat and scores")
    elif name == "crj_rules.json":
        from .crj import FORMAT

        if not isinstance(value, dict) or value.get("format") != FORMAT:
            raise ContractError("unexpected public rule document")
    elif name == "data_audit_net_new.json":
        validate_data_audit("net_new.json", value)
    elif name == "package_manifest.json":
        if not isinstance(value, dict) or not value:
            raise ContractError("empty package manifest")
        for record in value.values():
            if not isinstance(record, dict) or set(record) != {"bytes", "sha256"}:
                raise ContractError("invalid package manifest record")
    else:
        raise ContractError("unrecognized CRJ report")


def crj_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# opus085 CRJ candidate",
        "",
        "Official rows, prompt-grouped folds shared with A1. Arms differ only as named.",
        "V31-level gains are not measurable offline; see the handoff for the limits.",
        "",
        "| arm | balanced accuracy |",
        "|---|---:|",
    ]
    lines += [f"| {arm} | {v['balanced_accuracy']:.5f} |" for arm, v in summary["arms"].items()]
    proxy = summary["proxy"]
    lines += [
        "",
        "## Native composite (evaluation only)",
        "",
        f"Source: {proxy['source']}. Caveat: {proxy['caveat']}.",
        "",
        f"- native expert alone: {proxy['native_balanced_accuracy']:.5f}",
    ]
    lines += [
        f"- native composite with {arm}: {v['composite_balanced_accuracy']:.5f}"
        for arm, v in proxy["members"].items()
    ]
    lines += ["", "## Gates", ""]
    lines += [f"- {gate}: {status}" for gate, status in summary["gates"].items()]
    lines += ["", f"Decision: {summary['decision']}", ""]
    return "\n".join(lines)


def publish_crj(directory: Path, documents: dict[str, Any]) -> None:
    for name, value in documents.items():
        validate_crj(name, value)
    directory.parent.mkdir(parents=True, exist_ok=True)
    files = {name: _json(value) for name, value in documents.items()}
    files["summary.md"] = crj_markdown(documents["summary.json"])
    _install(directory, files)


def check_file(path: Path) -> None:
    """Repository guard entry for reports/opus085-*/."""
    if path.is_symlink():
        raise ContractError("unexpected link in public reports")
    family = path.parent.name
    if family == "opus085-data-audit":
        if path.name == "summary.md":
            accepted = json.loads(path.with_name("accepted.json").read_text())
            net_new = json.loads(path.with_name("net_new.json").read_text())
            if data_audit_markdown(accepted, net_new) != path.read_text():
                raise ContractError("public markdown differs from the validated counts")
        elif path.name in DATA_AUDIT:
            validate_data_audit(path.name, json.loads(path.read_text()))
        else:
            raise ContractError("unexpected data audit report file")
    elif family == "opus085-crj-v1":
        if path.name == "summary.md":
            summary = json.loads(path.with_name("summary.json").read_text())
            if crj_markdown(summary) != path.read_text():
                raise ContractError("public markdown differs from the validated metrics")
        elif path.name in CRJ_REPORT:
            validate_crj(path.name, json.loads(path.read_text()))
        else:
            raise ContractError("unexpected CRJ report file")
    else:
        raise ContractError("unknown opus085 report family")
