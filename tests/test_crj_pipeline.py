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


def norm(z):
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def write_native(paths, frame, logp, cfg):
    """Pinned native yardstick for a synthetic frame; the pin follows the fixture file."""
    from ntl_baseline.data import file_sha256

    target = paths["02"] / "proxy" / cfg["proxy"]["file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(logp, columns=list(LABELS))
    table.insert(0, "id", frame.id.to_numpy(dtype=str))
    table.to_csv(target, index=False)
    y = np.array([LABELS.index(m) for m in frame.label])
    pred = logp.argmax(1)
    cfg["proxy"] |= {
        "bytes": target.stat().st_size,
        "sha256": file_sha256(target),
        "expected_balanced_accuracy": float(
            np.mean([(pred[y == k] == k).mean() for k in range(len(LABELS))])
        ),
    }


def evaluation_fixture(tmp_path, informative, cfg):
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
    a1 = {k: tmp_path / "a1" / k for k in ("04", "05", "06")}
    write_preds(a1["05"] / "pred.npz", frame, norm(evid))
    for fold in range(5):
        keep = (frame.fold == fold).to_numpy()
        write_preds(a1["06"] / f"f{fold}/pred.npz", frame.loc[keep], norm(base)[keep])
    paths = {"02": tmp_path / "02", "05": tmp_path / "05"}
    write_json_new(paths["05"] / "skipped.json", {"reason": "gate"})
    write_native(paths, frame, norm(base), cfg)
    return data, a1, paths


@pytest.mark.parametrize("informative", [True, False])
def test_evaluation_decides_by_the_preregistered_gates(tmp_path, informative):
    cfg = crj_stages.load()
    cfg["evaluation"]["bootstrap_resamples"] = 200
    data, a1, paths = evaluation_fixture(tmp_path, informative, cfg)
    out = tmp_path / "out"
    out.mkdir()
    crj_stages.evaluation_stage(cfg, a1, paths, data, out, "a" * 40)
    decision = json.loads((out / "decision.json").read_text())
    evaluation = json.loads((out / "evaluation.json").read_text())
    assert decision["member"] == "D0" and not decision["d1_trained"]
    assert set(evaluation["arms"]) == {
        "D0M0",
        "D0M1",
        "D0_mixture_diagnostic",
        "D0_s1_diagnostic",
        "D0_composite_diagnostic",
        "native_diagnostic",
    }
    proxy = evaluation["proxy"]
    assert set(proxy["members"]) == {"D0"} and "composite_D1_minus_D0" not in proxy
    assert set(proxy["members"]["D0"]["native_plus_member"]) == {"0.1", "0.2", "0.3"}
    if informative:
        assert decision["crj_enabled"] and decision["decision"] == "submit_after_c1_scores"
        assert evaluation["nested"]["D0"]["counts"]["fixed"] > 0
    else:
        assert not decision["crj_enabled"] and decision["decision"] == "withdraw"
    rules = json.loads((out / "crj_rules.json").read_text())
    assert (len(rules["rules"]) > 0) == informative
    for f in out.iterdir():
        assert "synthetic fixture" not in f.read_text()


def d1_fixture(tmp_path, cfg, composite_drop):
    """D1 wins at member level on sol; on luna it breaks rows the native expert gets wrong."""
    data = synthetic_official(tmp_path)
    frame = crj_stages.official(data)
    y = np.array([LABELS.index(m) for m in frame.label])
    prompt = np.arange(len(y)) // len(LABELS)
    sol, terra = LABELS.index("gpt-5.6-sol"), LABELS.index("gpt-5.6-terra")
    luna, astra = LABELS.index("gpt-5.6-luna"), LABELS.index("gpt-6-astra")
    d0 = np.full((len(y), len(LABELS)), -9.0)
    d0[np.arange(len(y)), y] = -0.5
    gain = (y == sol) & (prompt < 30)
    d0[gain, terra], d0[gain, sol] = -0.4, -0.6  # D0 slightly wrong, the native expert right
    d1 = d0.copy()
    d1[gain, sol], d1[gain, terra] = -0.1, -3.0
    native = np.full_like(d0, -9.0)
    native[np.arange(len(y)), y] = -0.1
    loss = (y == luna) & (prompt < 10)
    if composite_drop:
        native[loss, astra], native[loss, luna] = -0.6, -0.9  # native wrong, D0 right
        d1[loss, astra], d1[loss, luna] = -0.05, -6.0  # D1 confidently wrong
    a1 = {k: tmp_path / "a1" / k for k in ("04", "05", "06")}
    write_preds(a1["05"] / "pred.npz", frame, norm(d0))
    paths = {"02": tmp_path / "02", "04": tmp_path / "04", "05": tmp_path / "05"}
    write_preds(paths["05"] / "s1/pred.npz", frame, norm(d1))
    for fold in range(5):
        keep = (frame.fold == fold).to_numpy()
        write_preds(a1["06"] / f"f{fold}/pred.npz", frame.loc[keep], norm(d0)[keep])
        write_preds(paths["05"] / f"f{fold}/pred.npz", frame.loc[keep], norm(d1)[keep])
    write_native(paths, frame, norm(native), cfg)
    return data, a1, paths


@pytest.mark.parametrize("composite_drop", [False, True])
def test_d1_member_also_needs_the_native_composite_not_to_drop(tmp_path, composite_drop):
    cfg = crj_stages.load()
    cfg["evaluation"]["bootstrap_resamples"] = 200
    data, a1, paths = d1_fixture(tmp_path, cfg, composite_drop)
    out = tmp_path / "out"
    out.mkdir()
    crj_stages.evaluation_stage(cfg, a1, paths, data, out, "a" * 40)
    evaluation = json.loads((out / "evaluation.json").read_text())
    decision = json.loads((out / "decision.json").read_text())
    member = evaluation["comparisons"]["D1M0_minus_D0M0"]
    assert member["delta"] >= 0.005 and member["fraction_positive"] >= 0.9
    composite = evaluation["proxy"]["composite_D1_minus_D0"]["delta"]
    assert decision["d1_trained"] and (composite < 0) == composite_drop
    assert decision["member"] == ("D0" if composite_drop else "D1")
    assert decision["decision"] == ("withdraw" if composite_drop else "submit_after_c1_scores")
    assert decision["composite_d1_minus_d0"] == pytest.approx(composite)
    # The whitelisted public summary carries the yardstick, its caveat and the gate outcome.
    paths |= {"03": tmp_path / "03", "06": out, "07": tmp_path / "07"}
    (paths["03"] / "audit").mkdir(parents=True)
    write_json_new(paths["03"] / "d1.json", {"gate": "pass"})
    committed = ROOT / cfg["pins"]["data_audit_report"]
    (paths["03"] / "audit/net_new.json").write_text(committed.read_text())
    paths["07"].mkdir()
    report = tmp_path / "08"
    report.mkdir()
    job = {"commit": "a" * 40, "resources": {}}
    crj_stages.report_stage(cfg, paths, job, report)
    summary = json.loads((report / "public/summary.json").read_text())
    for name in ("summary.json", "crj_rules.json", "data_audit_net_new.json"):
        crj_report.validate_crj(name, json.loads((report / "public" / name).read_text()))
    assert summary["gates"]["d1_composite"] == ("fail" if composite_drop else "pass")
    assert summary["gates"]["d1_member"] == ("fail" if composite_drop else "pass")
    assert "true prompt groups" in summary["proxy"]["caveat"]
    assert summary["proxy"]["composite_D1_minus_D0"]["delta"] == pytest.approx(composite)
    assert "native composite" in (report / "public/summary.md").read_text()


def test_sources_stage_also_pins_the_native_yardstick(tmp_path, monkeypatch):
    from ntl_member import extra_sources

    cfg = crj_stages.load()
    calls = []
    monkeypatch.setattr(extra_sources, "replay_files", lambda registry, root: 0)

    def download(ref, version, name, dest, expected, opener=None):
        calls.append((ref, version, name, expected))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x" * expected)
        return {"bytes": expected, "sha256": "0" * 64}

    monkeypatch.setattr(extra_sources, "download", download)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ContractError, match="SHA-256"):
        crj_stages.sources_stage(cfg, out)
    pin = cfg["proxy"]
    assert calls == [(pin["dataset"], pin["version"], pin["file"], pin["bytes"])]
    assert not (out / "sources.json").exists()


def test_family_caps_bound_the_sibling_ratio_and_the_ceiling():
    counts = {
        "gemini-3.7-flash": 3000,
        "gemini-3.8-flash": 20000,
        "gpt-5.5": 13000,
        "gpt-6-astra": 11000,
        "kimi-k3": 2600,
        "qwen3.8-max": 4500,
    }
    caps = crj_stages.family_caps(counts, 2.0, 12000)
    assert caps == {
        "gemini-3.7-flash": 3000,
        "gemini-3.8-flash": 6000,
        "gpt-5.5": 12000,
        "gpt-6-astra": 11000,
        "kimi-k3": 2600,
        "qwen3.8-max": 4500,
    }


def pool_frame(per_class):
    rows = []
    for label, n in per_class.items():
        for i in range(n):
            key = f"{label}-{i:05d}"
            rows.append({"row_key": key, "text_sha256": key, "label": label, "tier": "ABC"[i % 3]})
    return pd.DataFrame(rows)


D1_CFG = {
    "sampling": "family_balanced",
    "sibling_ratio": 2.0,
    "max_rows_per_class": 50,
    "max_projected_stage1_hours": 10.0,
}


def test_d1_sample_is_family_balanced_and_falls_back_to_the_a1_cap_over_time():
    merged = pool_frame({"gpt-5.5": 80, "gpt-6-astra": 30, "gemini-3.7-flash": 10, "kimi-k3": 5})
    sample, record = crj_stages.d1_sample(merged, D1_CFG, a1_cap=20, seed=0, seconds_per_row=1.0)
    assert record["sampling"] == "family_balanced" and not record["fallback"]
    assert sample.label.value_counts().to_dict() == {
        "gpt-5.5": 50,
        "gpt-6-astra": 30,
        "gemini-3.7-flash": 10,
        "kimi-k3": 5,
    }
    assert sample.row_key.is_unique and sample.text_sha256.is_monotonic_increasing
    assert record["projected_stage1_hours"] == pytest.approx(95 / 3600)
    again, _ = crj_stages.d1_sample(merged, D1_CFG, a1_cap=20, seed=0, seconds_per_row=1.0)
    assert again.row_key.tolist() == sample.row_key.tolist()
    slow, record = crj_stages.d1_sample(merged, D1_CFG, a1_cap=20, seed=0, seconds_per_row=400.0)
    assert record["sampling"] == "a1_cap" and record["fallback"]
    assert slow.label.value_counts().max() == 20
    plain, record = crj_stages.d1_sample(
        merged, {**D1_CFG, "sampling": "a1_cap"}, a1_cap=20, seed=0, seconds_per_row=1.0
    )
    assert record["sampling"] == "a1_cap" and not record["fallback"]
    assert plain.label.value_counts().max() == 20
    with pytest.raises(ContractError):
        crj_stages.d1_sample(merged, {**D1_CFG, "sampling": "x"}, 20, 0, 1.0)


def test_a1_seconds_per_row_accounts_for_a_resumed_stage(tmp_path):
    stage1 = tmp_path / "04"
    stage1.mkdir()
    write_json_new(
        stage1 / "timing.json", {"seconds": 900.0, "global_step": 100, "resumed_step": 40}
    )
    sample = tmp_path / "03"
    sample.mkdir()
    pool_frame({"gpt-5.5": 30}).to_parquet(sample / "stage1_sample.parquet", index=False)
    assert crj_stages.a1_seconds_per_row({"03": sample, "04": stage1}) == pytest.approx(50.0)


def synthetic_pool(per_class, prefix):
    rows = []
    for label, n in per_class.items():
        for i in range(n):
            key = f"{prefix}{label}-{i:05d}"
            rows.append(
                {
                    "row_key": key,
                    "text_sha256": key,
                    "text": "fixture words " * 8,
                    "label": label,
                    "family": label.split("-")[0],
                    "word_count": 16,
                    "source_dataset": "owner/source",
                    "source_file": "rows.parquet",
                    "source_version": 1,
                    "source_license": "CC0 1.0",
                    "license_basis": "public_metadata",
                    "prompt_group": f"g{i // 4}",
                    "tier": "ABC"[i % 3],
                    "gen_route": "",
                    "gen_served_model": "",
                    "served_model_variant": False,
                    "gen_reasoning": "",
                    "gen_date": "2026-10-20",
                    "date_basis": "row",
                    "flag_kb_proxy": False,
                    "flag_kb_proxy_after_ruling": False,
                }
            )
    return pd.DataFrame(rows)[crj_stages.POOL_SCHEMA]


def test_data_stage_writes_the_preregistered_d1_sample(tmp_path, monkeypatch):
    from ntl_member import extra_sources

    cfg = crj_stages.load()
    committed = json.loads((ROOT / cfg["pins"]["data_audit_report"]).read_text())
    a1 = {k: tmp_path / "a1" / k for k in ("01", "02", "03", "04", "08")}
    for path in a1.values():
        path.mkdir(parents=True)
    pool = synthetic_pool({"gpt-5.5": 30, "gpt-6-astra": 10, "kimi-k3": 4}, "p")
    pool.to_parquet(a1["03"] / "pool_rows.parquet", index=False)
    pool.head(20).to_parquet(a1["03"] / "stage1_sample.parquet", index=False)
    write_json_new(a1["01"] / "smoke.json", {"per_class_cap": 8})
    write_json_new(
        a1["04"] / "timing.json", {"seconds": 40.0, "global_step": 10, "resumed_step": 0}
    )
    recall = {label: {"recall": 0.4 if label.startswith("gpt") else 0.9} for label in LABELS}
    write_json_new(a1["08"] / "evaluation.json", {"arms": {"S2": {"per_class": recall}}})
    new = synthetic_pool({"gpt-5.5": 6, "kimi-k3": 2}, "n").rename(
        columns={"prompt_group": "pool_prompt_group"}
    )

    def audit(registry, files, download_dir, pool_rows, data, out, a1_cfg, search):
        out.mkdir(parents=True)
        new.to_parquet(out / "net_new_rows.parquet", index=False)
        write_json_new(out / "source_metadata_live.json", {"owner/source": {"license": "CC0 1.0"}})
        return {"net_new.json": committed}

    monkeypatch.setattr(extra_sources, "run_audit", audit)
    cfg["d1"] |= {"sampling": "family_balanced", "max_rows_per_class": 12}
    out = tmp_path / "out"
    out.mkdir()
    crj_stages.data_stage(cfg, a1, tmp_path, tmp_path, out)
    record = json.loads((out / "d1.json").read_text())
    sample = pd.read_parquet(out / "d1_stage1_sample.parquet")
    assert record["sampling"] == "family_balanced" and not record["fallback"]
    assert record["caps"] == {"gpt-5.5": 12, "gpt-6-astra": 10, "kimi-k3": 6}
    assert sample.label.value_counts().to_dict() == {"gpt-5.5": 12, "gpt-6-astra": 10, "kimi-k3": 6}
    assert record["d1_sample_rows"] == 28 and record["gate"] in {"pass", "fail"}
    assert record["projected_stage1_hours"] == pytest.approx(28 * 2.0 / 3600)
    assert len(pd.read_parquet(out / "d1_pool_rows.parquet")) == len(pool) + len(new)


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
                "proxy": {
                    "source": "yuna5577/ntl-reference-lm-likelihood-features v1 (CC0 1.0)",
                    "caveat": "folds inferred and scores calibrated with true prompt groups",
                    "native_balanced_accuracy": 0.68,
                    "members": {},
                },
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
