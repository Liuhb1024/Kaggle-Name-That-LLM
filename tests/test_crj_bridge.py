"""C3 notebook patch: C1 cells unchanged, closable CRJ cells, fallback to the C1 output."""

import ast
import json

import numpy as np
import pandas as pd
import pytest

from ntl_baseline.artifacts import directory_hashes, write_json_new
from ntl_baseline.constants import LABELS
from ntl_baseline.data import file_sha256
from ntl_member import crj, crj_bridge
from ntl_member import v31_bridge as c1

C1 = ("owner/member", 1, "c" * 64)
CRJ = ("owner/crj", 2, "d" * 64)


def fixture():
    sources = [
        "# unchanged",
        "AQ8V5 = [adapter_dir('x')]",
        "%%writefile comp_stack.py\n...",
        "def run(cmd, env=None):\n    pass",
        'MODELS = [\n    {"name": "q8v5", "adapters": AQ8V5},\n]\n'
        "if FAST_COMMIT:\n    pass\nelse:\n    code = run(cmd, env=None)",
        "# GLM stage",
        "refined_lp = post_model.predict_log_probability(base_lp, texts)\nprint('post')",
        "# credits",
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": [
            dict(cell_type="code", source=[s], metadata={}, outputs=["x"], execution_count=1)
            for s in sources
        ],
    }


def test_c3_keeps_every_c1_cell_and_inserts_three_parseable_cells():
    original = fixture()
    snapshot = json.dumps(original)
    reference, _ = c1.patch(fixture(), "C1", *C1)
    result, evidence = crj_bridge.patch(original, C1, CRJ)
    assert json.dumps(original) == snapshot
    ids = [cell.get("id") for cell in result["cells"]]
    for name in ("crj-asset", "crj-readout", "crj-apply"):
        assert ids.count(name) == 1
    assert ids.index("crj-asset") == ids.index("q8pool-asset") + 1
    assert ids.index("crj-readout") == ids.index("q8pool-anchor") + 1
    post = next(
        i for i, c in enumerate(result["cells"]) if crj_bridge.POST_MARKER in "".join(c["source"])
    )
    assert ids.index("crj-apply") == post + 1
    kept = [
        c for c in result["cells"] if c.get("id") not in {"crj-asset", "crj-readout", "crj-apply"}
    ]
    assert ["".join(c["source"]) for c in kept] == [
        "".join(c["source"]) for c in reference["cells"]
    ]
    for cell in result["cells"]:
        assert not cell["outputs"] and cell["execution_count"] is None
        if cell.get("id", "").startswith("crj-"):
            ast.parse("".join(cell["source"]))
    assert "d" * 64 in evidence and "C1 cell audit" in evidence


def test_c3_requires_a_unique_post_processing_marker():
    payload = fixture()
    payload["cells"].append(payload["cells"][6])
    with pytest.raises(ValueError, match="marker"):
        crj_bridge.patch(payload, C1, CRJ)
    payload = fixture()
    del payload["cells"][6]
    with pytest.raises(ValueError, match="marker"):
        crj_bridge.patch(payload, C1, CRJ)


def package(tmp_path, mount="crj"):
    root = tmp_path / mount
    for name in crj_bridge.CRJ_FILES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("fixture")
    (root / "crj_rules.json").write_text(
        json.dumps(
            crj.rules_document([], {"excluded_families": ["glm"], "max_change_fraction": 0.03}, {})
        )
    )
    entries = {
        name: {"bytes": (root / name).stat().st_size, "sha256": digest}
        for name, digest in directory_hashes(root).items()
    }
    write_json_new(root / "MANIFEST.json", entries)
    return root, file_sha256(root / "MANIFEST.json")


def test_asset_cell_verifies_the_mounted_package(tmp_path):
    root, digest = package(tmp_path)
    result, _ = crj_bridge.patch(fixture(), C1, ("owner/crj", 2, digest))
    cell = next(c for c in result["cells"] if c.get("id") == "crj-asset")
    source = "".join(cell["source"]).replace("/kaggle/input", str(tmp_path))
    env = {}
    exec(source, env)
    assert env["AS1"] == [str(root.resolve() / "q8pool_s1")] and env["CRJ_ENABLED"] is True
    (root / "q8pool_s1/heads.safetensors").write_text("fixturF")
    with pytest.raises(ValueError, match="payload"):
        exec(source, {})


def apply_env(tmp_path, rules, *, fast=False, refined=None, cap=1.0):
    tmp_path.mkdir(parents=True, exist_ok=True)
    n = 4
    ids = [f"t{i}" for i in range(n)]
    sol, terra = LABELS.index("gpt-5.6-sol"), LABELS.index("gpt-5.6-terra")
    base = np.full((n, len(LABELS)), -9.0)
    base[:, sol], base[:, terra] = -0.2, -1.5
    evidence = np.full((n, len(LABELS)), -9.0)
    evidence[:, terra] = -0.1
    evidence[:, sol] = -4.0
    out = tmp_path / "submission.parquet"
    pd.DataFrame({"id": ids, "model": "gpt-5.6-sol"}).to_parquet(out, index=False)
    s1 = tmp_path / "s1.npz"
    np.savez(s1, ids=np.array(ids), labels=np.array(LABELS), logits=evidence)
    doc = crj.rules_document(rules, {"excluded_families": ["glm"], "max_change_fraction": cap}, {})
    return {
        "CRJ_ENABLED": True,
        "FAST_COMMIT": fast,
        "CRJ_STATUS": "readout_ok",
        "CRJ_RULES_DOC": doc,
        "CRJ_S1_PATH": s1,
        "OUT": str(out),
        "labels": list(LABELS),
        "refined_lp": base if refined is None else refined,
        "query_df": pd.DataFrame({"id": ids, "text": ["plain", "plain", "an em—dash", "x"]}),
    }, out


def apply_source():
    result, _ = crj_bridge.patch(fixture(), C1, CRJ)
    return "".join(next(c for c in result["cells"] if c.get("id") == "crj-apply")["source"])


def test_apply_cell_rejudges_within_the_cap_and_writes_the_contract(tmp_path):
    env, out = apply_env(tmp_path, [crj.Rule("gpt-5.6-sol", "gpt-5.6-terra", 1.0)])
    exec(apply_source(), env)
    written = pd.read_parquet(out)
    assert list(written.columns) == ["id", "model"] and written.id.tolist() == [
        "t0",
        "t1",
        "t2",
        "t3",
    ]
    assert written.model.tolist() == ["gpt-5.6-terra"] * 4
    assert env["CRJ_STATUS"] == "applied: 4 rows"


def test_apply_cell_falls_back_to_c1_output_on_cap_misalignment_or_smoke(tmp_path):
    rule = [crj.Rule("gpt-5.6-sol", "gpt-5.6-terra", 1.0)]
    env, out = apply_env(tmp_path / "a", rule, cap=0.1)
    before = out.read_bytes()
    exec(apply_source(), env)
    assert out.read_bytes() == before and env["CRJ_STATUS"].startswith("disabled_cap")
    env, out = apply_env(tmp_path / "b", rule, refined=np.zeros((3, len(LABELS))))
    exec(apply_source(), env)
    assert env["CRJ_STATUS"].startswith("apply_failed") and set(pd.read_parquet(out).model) == {
        "gpt-5.6-sol"
    }
    env, out = apply_env(tmp_path / "c", rule, fast=True)
    exec(apply_source(), env)
    assert env["CRJ_STATUS"].startswith("smoke") and set(pd.read_parquet(out).model) == {
        "gpt-5.6-sol"
    }


def test_apply_cell_refuses_a_reordered_submission(tmp_path):
    rule = [crj.Rule("gpt-5.6-sol", "gpt-5.6-terra", 1.0)]
    env, out = apply_env(tmp_path, rule)
    frame = pd.read_parquet(out).iloc[::-1]
    frame.to_parquet(out, index=False)
    before = out.read_bytes()
    exec(apply_source(), env)
    assert env["CRJ_STATUS"].startswith("apply_failed") and out.read_bytes() == before


RULE = [crj.Rule("gpt-5.6-sol", "gpt-5.6-terra", 1.0)]


def leftovers(out):
    return sorted(p.name for p in out.parent.iterdir() if p.name not in {out.name, "s1.npz"})


def test_apply_cell_leaves_only_the_replaced_submission(tmp_path):
    env, out = apply_env(tmp_path, RULE)
    exec(apply_source(), env)
    assert env["CRJ_STATUS"] == "applied: 4 rows" and leftovers(out) == []
    assert pd.read_parquet(out).model.tolist() == ["gpt-5.6-terra"] * 4


def test_apply_cell_keeps_the_c1_file_when_the_write_tears_halfway(tmp_path, monkeypatch):
    env, out = apply_env(tmp_path, RULE)
    before = out.read_bytes()

    def torn(self, path, *args, **kwargs):
        with open(path, "wb") as stream:
            stream.write(before[: len(before) // 2])
        raise OSError("No space left on device")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", torn)
    exec(apply_source(), env)
    assert out.read_bytes() == before and leftovers(out) == []
    assert env["CRJ_STATUS"] == "apply_failed: OSError"


def test_apply_cell_replaces_only_after_the_temporary_file_reads_back(tmp_path, monkeypatch):
    env, out = apply_env(tmp_path, RULE)
    before = out.read_bytes()
    real = pd.DataFrame.to_parquet

    def short(self, path, *args, **kwargs):
        return real(self.iloc[:-1], path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", short)
    exec(apply_source(), env)
    assert out.read_bytes() == before and leftovers(out) == []
    assert env["CRJ_STATUS"].startswith("apply_failed")


def test_apply_cell_keeps_the_c1_file_when_the_rename_fails(tmp_path, monkeypatch):
    import os

    env, out = apply_env(tmp_path, RULE)
    before = out.read_bytes()

    def refuse(src, dst):
        raise OSError("cross-device link")

    monkeypatch.setattr(os, "replace", refuse)
    exec(apply_source(), env)
    assert out.read_bytes() == before and leftovers(out) == []
    assert env["CRJ_STATUS"] == "apply_failed: OSError"


def test_apply_cell_ignores_a_stale_temporary_file(tmp_path):
    env, out = apply_env(tmp_path, RULE)
    stale = out.parent / (out.name + ".crj-tmp")
    stale.write_bytes(b"stale")
    exec(apply_source(), env)
    assert env["CRJ_STATUS"] == "applied: 4 rows"
    assert pd.read_parquet(out).model.tolist() == ["gpt-5.6-terra"] * 4
    assert stale.read_bytes() == b"stale"
