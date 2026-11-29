"""Orchestration, A1 reuse, D1 gate, decision rule and failure recovery for opus085."""

import argparse
import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ntl_baseline.artifacts import directory_hashes, write_json_new
from ntl_baseline.constants import LABELS, ContractError
from ntl_member import crj_pipeline, crj_report, crj_stages

ROOT = Path(__file__).resolve().parents[1]


def test_plan_needs_only_the_standard_library(tmp_path):
    env = {"PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-S", "-m", "ntl_member.crj_plan"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    lines = result.stdout.splitlines()
    assert (
        len(lines) == 9
        and lines[0].startswith("00 preflight")
        and lines[-1].startswith("08 report")
    )


def fake_a1(root, cfg, stages=crj_stages.A1_STAGES):
    root.mkdir(parents=True)
    write_json_new(
        root / "run.json",
        {"commit": cfg["pins"]["a1_commit"], "config_sha256": cfg["pins"]["a1_config_sha256"]},
    )
    for name in stages.values():
        out = root / name / "attempt-1/output"
        out.mkdir(parents=True)
        (out / "marker.txt").write_text(name)
        write_json_new(
            out.parent / "completed.json", {"signature": "x", "outputs": directory_hashes(out)}
        )
    return root


def test_a1_reuse_is_digest_and_commit_checked(tmp_path):
    cfg = crj_stages.load()
    root = fake_a1(tmp_path / "a1", cfg)
    paths = crj_stages.a1_outputs(root, cfg)
    assert set(paths) == set(crj_stages.A1_STAGES)
    (paths["06"] / "marker.txt").write_text("changed after completion")
    with pytest.raises(ContractError, match="digest"):
        crj_stages.a1_outputs(root, cfg)
    other = fake_a1(tmp_path / "other", cfg)
    write_json_new(other / "run.json.new", {})
    (other / "run.json").write_text(json.dumps({"commit": "f" * 40, "config_sha256": "0"}))
    with pytest.raises(ContractError, match="reviewed training commit"):
        crj_stages.a1_outputs(other, cfg)


def test_d1_stages_skip_cleanly_when_the_gate_fails(tmp_path):
    paths = {"03": tmp_path / "03"}
    write_json_new(paths["03"] / "d1.json", {"gate": "fail"})
    for worker in (crj_stages.d1_stage1, crj_stages.d1_stage2):
        out = tmp_path / worker.__name__
        out.mkdir()
        if worker is crj_stages.d1_stage1:
            worker({}, paths, tmp_path, out, [])
        else:
            worker({}, paths, tmp_path, tmp_path, out, [])
        assert json.loads((out / "skipped.json").read_text())["reason"]


def test_swap_moves_argmax_to_the_rejudged_label():
    base = np.log(np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]]))
    out = crj_stages.swap_logp(base, np.array([1, 1]))
    assert out.argmax(1).tolist() == [1, 1] and np.allclose(out[1], base[1])
    assert np.allclose(sorted(out[0]), sorted(base[0]))


def synthetic_official(tmp_path):
    rows = [
        {
            "id": f"s{g}-{i}",
            "prompt_id": f"p{g}",
            "model": label,
            "text": f"synthetic fixture prose {g} {i} " * 6,
        }
        for g in range(60)
        for i, label in enumerate(LABELS)
    ]
    path = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_preds(path, frame, logp):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        ids=frame.id.to_numpy(dtype=str),
        plain=logp,
        centered=logp,
        bias=np.zeros(len(LABELS)),
    )


def evaluation_fixture(tmp_path, informative):
    data = synthetic_official(tmp_path)
    frame = crj_stages.official(data)
    y = np.array([LABELS.index(m) for m in frame.label])
    sol, terra = LABELS.index("gpt-5.6-sol"), LABELS.index("gpt-5.6-terra")
    base = np.full((len(y), len(LABELS)), -9.0)
    base[np.arange(len(y)), y] = -0.5
    confused = (y == terra) & (np.arange(len(y)) // len(LABELS) % 2 == 0)  # under the 3% cap
    base[confused, sol], base[confused, terra] = -0.4, -0.9
    evid = base.copy()
    if informative:
        evid[confused, terra], evid[confused, sol] = -0.1, -4.0
    norm = lambda z: z - np.log(np.exp(z).sum(1, keepdims=True))  # noqa: E731
    a1 = {k: tmp_path / "a1" / k for k in ("04", "05", "06")}
    write_preds(a1["05"] / "pred.npz", frame, norm(evid))
    for fold in range(5):
        keep = (frame.fold == fold).to_numpy()
        write_preds(a1["06"] / f"f{fold}/pred.npz", frame.loc[keep], norm(base)[keep])
    paths = {"05": tmp_path / "05"}
    write_json_new(paths["05"] / "skipped.json", {"reason": "gate"})
    return data, a1, paths


@pytest.mark.parametrize("informative", [True, False])
def test_evaluation_decides_by_the_preregistered_gates(tmp_path, informative):
    data, a1, paths = evaluation_fixture(tmp_path, informative)
    cfg = crj_stages.load()
    cfg["evaluation"]["bootstrap_resamples"] = 200
    out = tmp_path / "out"
    out.mkdir()
    crj_stages.evaluation_stage(cfg, a1, paths, data, out, "a" * 40)
    decision = json.loads((out / "decision.json").read_text())
    evaluation = json.loads((out / "evaluation.json").read_text())
    assert decision["member"] == "D0" and not decision["d1_trained"]
    assert set(evaluation["arms"]) == {"D0M0", "D0M1", "D0_mixture_diagnostic", "D0_s1_diagnostic"}
    if informative:
        assert decision["crj_enabled"] and decision["decision"] == "submit_after_c1_scores"
        assert evaluation["nested"]["D0"]["counts"]["fixed"] > 0
    else:
        assert not decision["crj_enabled"] and decision["decision"] == "withdraw"
    rules = json.loads((out / "crj_rules.json").read_text())
    assert (len(rules["rules"]) > 0) == informative
    for f in out.iterdir():
        assert "synthetic fixture" not in f.read_text()


def test_data_replay_must_reproduce_the_committed_counts(tmp_path, monkeypatch):
    from ntl_member import extra_sources

    cfg = crj_stages.load()
    committed = json.loads((ROOT / cfg["pins"]["data_audit_report"]).read_text())
    changed = json.loads(json.dumps(committed))
    changed["rows_by_class"]["qwen3.8-max"] += 1
    monkeypatch.setattr(extra_sources, "run_audit", lambda *a, **k: {"net_new.json": changed})
    with pytest.raises(ContractError, match="drifted"):
        crj_stages.data_stage(
            cfg, {"02": tmp_path, "03": tmp_path}, tmp_path, tmp_path, tmp_path / "out"
        )


def test_readouts_run_children_before_the_v31_reference(tmp_path, monkeypatch):
    from ntl_member import package, v31_bridge

    calls = []
    frame = pd.DataFrame({"id": ["a", "b"], "text": ["x y", "y z"]})

    def child(command, payload, work, tag, python=sys.executable):
        calls.append(tag)
        np.savez(payload["output"], ids=np.array(["a", "b"]), plain=np.zeros((2, len(LABELS))))
        write_json_new(Path(payload["output"]).with_suffix(".json"), {"peak_reserved_bytes": 1})

    monkeypatch.setattr(crj_stages, "child", child)
    monkeypatch.setattr(v31_bridge, "extract_scripts", lambda s, d: d.mkdir())
    monkeypatch.setattr(
        package,
        "reference_predict",
        lambda *a: calls.append("v31") or np.zeros((2, len(LABELS))),
    )
    crj_stages.readouts(tmp_path, tmp_path, frame, tmp_path / "work", tmp_path, tmp_path)
    assert calls == ["own-fp16", "own-bf16", "v31"]

    def oom(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "own-predict")

    monkeypatch.setattr(crj_stages, "child", oom)
    with pytest.raises(subprocess.CalledProcessError):
        crj_stages.readouts(tmp_path, tmp_path, frame, tmp_path / "again", tmp_path, tmp_path)


def test_failed_stage_resumes_without_rerunning_completed_work(tmp_path, monkeypatch):
    root = tmp_path / "artifacts/crj"
    root.mkdir(parents=True)
    a1 = tmp_path / "artifacts/a1"
    a1.mkdir(parents=True)
    monkeypatch.setattr(crj_pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(crj_pipeline, "REPORT", tmp_path / "reports/opus085-crj-v1")
    monkeypatch.setattr(crj_pipeline, "sampling", lambda *a: nullcontext())
    from ntl_member import pipeline

    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    visited = []
    failures = {"01": 1}

    def worker(cmd, **kwargs):
        job = json.loads(Path(cmd[-1]).read_text())
        stage, out = job["stage"], Path(job["output"])
        visited.append(stage)
        if failures.get(stage):
            failures[stage] -= 1
            raise subprocess.CalledProcessError(1, cmd)  # e.g. CUDA out of memory
        write_json_new(out.parent / "resources.json", {"seconds": 1})
        if stage == "06":
            write_json_new(out / "decision.json", {"decision": "withdraw"})
        if stage == "07":
            write_json_new(out / "package.json", {"decision": "withdraw"})
        if stage == "08":
            summary = {
                "commit": "a" * 40,
                "a1_commit": "b" * 40,
                "config_sha256": "c" * 64,
                "fold_sha256": "d" * 64,
                "arms": {},
                "crj": {},
                "decision": "withdraw",
                "gates": {"crj": "fail"},
                "resources": {},
                "versions": {},
            }
            crj_report.publish_crj(out / "public", {"summary.json": summary})
        (out / "done.txt").write_text(stage)

    monkeypatch.setattr(crj_pipeline.subprocess, "run", worker)
    args = argparse.Namespace(commit="a" * 40, python="unused", a1_root=str(a1), resume=False)
    with pytest.raises(subprocess.CalledProcessError):
        crj_pipeline.execute(args, root)
    assert (root / "01-probe/attempt-1/failed.json").is_file()
    args.resume = True
    crj_pipeline.execute(args, root)
    assert visited == ["00", "01", "01", "02", "03", "04", "05", "06", "07", "08"]
    assert json.loads((root / "completed.json").read_text())["decision"]["decision"] == "withdraw"
    assert (tmp_path / "reports/opus085-crj-v1/summary.md").is_file()
    (root / "03-data/attempt-1/output/done.txt").write_text("tampered")
    with pytest.raises(ContractError, match="digest"):
        crj_pipeline.execute(args, root)
