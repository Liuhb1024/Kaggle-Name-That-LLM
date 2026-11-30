"""Stage workers for the opus085 CRJ candidate. Sample-level material stays private.

The candidate reuses the completed A1 run by reference. Every A1 stage directory it reads is
digest-checked against that run's ``completed.json``. GPU readouts run in short-lived child
processes so that the V31 reference runner never shares a device with a resident model.
"""

import json
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ntl_baseline.artifacts import directory_hashes, write_json_new, write_parquet_new
from ntl_baseline.constants import LABELS, ContractError
from ntl_baseline.data import file_sha256

from . import crj
from .config import ROOT, fold_digest
from .config import load as load_a1

CONFIG = ROOT / "configs/crj_v1.toml"
A1_STAGES = {
    "00": "00-preflight",
    "01": "01-smoke",
    "02": "02-download",
    "03": "03-data",
    "04": "04-stage1",
    "05": "05-eval_s1",
    "06": "06-stage2",
    "08": "08-eval_s2",
}


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load(path: Path = CONFIG) -> dict[str, Any]:
    with path.open("rb") as stream:
        cfg = tomllib.load(stream)
    for key in ("pins", "crj", "gates", "evaluation", "kaggle", "proxy", "d1"):
        if not isinstance(cfg.get(key), dict):
            raise ContractError(f"missing CRJ configuration section {key}")
    if cfg["crj"]["excluded_families"] != ["glm"] or not 0 < cfg["crj"]["max_change_fraction"] < 1:
        raise ContractError("unexpected CRJ preregistration")
    if not 0 < cfg["proxy"]["native_share"] < 1 or cfg["proxy"]["license"] != "CC0 1.0":
        raise ContractError("unexpected native yardstick preregistration")
    return cfg


def a1_outputs(a1_root: Path, cfg: dict[str, Any]) -> dict[str, Path]:
    """Locate and digest-check the completed A1 stages that the candidate depends on."""
    run = read(a1_root / "run.json")
    if run != {
        "commit": cfg["pins"]["a1_commit"],
        "config_sha256": cfg["pins"]["a1_config_sha256"],
    }:
        raise ContractError("A1 run root is not the reviewed training commit and configuration")
    paths = {}
    for key, name in A1_STAGES.items():
        attempts = sorted(
            (p for p in (a1_root / name).glob("attempt-*") if (p / "completed.json").is_file()),
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not attempts:
            raise ContractError(f"A1 stage {name} has no completed attempt")
        record = read(attempts[-1] / "completed.json")
        payload = Path(record.get("reference", attempts[-1] / "output"))
        if not payload.is_dir() or directory_hashes(payload) != record["outputs"]:
            raise ContractError(f"A1 stage {name} output digest mismatch")
        paths[key] = payload
    return paths


def official(data: Path) -> pd.DataFrame:
    from .stages import official as frame

    return frame(data)


def preflight(cfg: dict[str, Any], a1: dict[str, Path], data: Path, out: Path) -> None:
    a1_cfg = load_a1()
    if file_sha256(data) != a1_cfg["integrity"]["official_train"]:
        raise ContractError("official train SHA-256 mismatch")
    frame = official(data)
    if fold_digest(frame) != cfg["pins"]["folds_digest"]:
        raise ContractError("official prompt folds mismatch")
    folds = pd.read_parquet(a1["00"] / "folds.parquet")
    if fold_digest(folds) != cfg["pins"]["folds_digest"]:
        raise ContractError("A1 fold file differs from the preregistered folds")
    if file_sha256(a1["00"] / "source.json") != cfg["pins"]["v31_json_sha256"]:
        raise ContractError("A1 V31 source digest mismatch")
    if shutil.disk_usage(out).free < 40 * 1024**3:
        raise ContractError("CRJ run needs 40 GiB free")
    write_json_new(
        out / "inputs.json",
        {
            "a1": {key: str(path) for key, path in a1.items()},
            "official_train": file_sha256(data),
            "folds": cfg["pins"]["folds_digest"],
            "smoke": read(a1["01"] / "smoke.json"),
        },
    )


def child(
    command: str, payload: dict[str, Any], work: Path, tag: str, python: str = sys.executable
) -> None:
    """Run one GPU readout in a separate process; the parent never initializes CUDA."""
    job = work / f"{tag}.job.json"
    write_json_new(job, payload)
    with (work / f"{tag}.log").open("x") as log:
        subprocess.run(
            [python, "-m", "ntl_member.crj_stages", command, str(job)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def own_predict(job: dict[str, Any]) -> None:
    """Child entry: our V31-aligned readout of one member, with CUDA peaks and throughput."""
    import torch

    from .train import predict

    frame = pd.read_parquet(job["rows"])
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    plain, _ = predict(Path(job["base"]), Path(job["member"]), frame, load_a1(), job["dtype"])
    seconds = time.monotonic() - start
    np.savez(job["output"], ids=frame.id.to_numpy(dtype=str), plain=plain)
    write_json_new(
        Path(job["output"]).with_suffix(".json"),
        {
            "seconds": seconds,
            "rows": len(frame),
            "rows_per_second": len(frame) / max(seconds, 1e-9),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
    )


def readouts(
    base: Path, member: Path, frame: pd.DataFrame, work: Path, source: Path, data: Path
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Our fp16 and bf16 readouts (children), then the pinned V31 runner on the same rows."""
    from .package import reference_predict
    from .v31_bridge import extract_scripts

    work.mkdir(parents=True, exist_ok=True)
    rows = work / "rows.parquet"
    write_parquet_new(rows, frame)
    ours, stats = {}, {}
    for dtype in ("fp16", "bf16"):
        output = work / f"own-{dtype}.npz"
        payload = {
            "base": str(base),
            "member": str(member),
            "rows": str(rows),
            "dtype": dtype,
            "output": str(output),
        }
        child("own-predict", payload, work, f"own-{dtype}")
        with np.load(output, allow_pickle=False) as result:
            if result["ids"].tolist() != frame.id.astype(str).tolist():
                raise ContractError("own readout row order differs")
            ours[dtype] = result["plain"]
        stats[dtype] = read(output.with_suffix(".json"))
    scripts = work / "v31"
    extract_scripts(source, scripts)
    reference = reference_predict(
        scripts, base, [member], data, frame[["id", "text"]], work / "ref"
    )
    return ours, reference, stats


def parity(ours: dict[str, np.ndarray], reference: np.ndarray, gates: dict[str, Any]) -> dict:
    from .package import v31_export_logp

    fp, bf = ours["fp16"], ours["bf16"]
    difference = v31_export_logp(fp) - reference
    result = {
        "argmax_agreement": float(np.mean(fp.argmax(1) == reference.argmax(1))),
        "mean_abs_logp": float(np.abs(difference).mean()),
        "relative_error": float(
            np.linalg.norm(difference) / max(float(np.linalg.norm(reference)), 1e-12)
        ),
        "precision_argmax_agreement": float(np.mean(fp.argmax(1) == bf.argmax(1))),
    }
    if (
        result["argmax_agreement"] < gates["parity_argmax_agreement"]
        or result["mean_abs_logp"] > gates["parity_mean_abs_logp"]
        or result["precision_argmax_agreement"] < 0.99
    ):
        raise ContractError(f"S1 readout parity failed: {result}")
    return result


def probe(cfg: dict[str, Any], a1: dict[str, Path], base: Path, data: Path, out: Path) -> None:
    """Short readout of the pool-only member on synthetic anchors: VRAM, throughput, parity."""
    from .package import ANCHORS

    frame = pd.DataFrame(
        {
            "id": [f"probe{i}" for i in range(len(ANCHORS))],
            "text": ANCHORS,
            "prompt_group": "probe",
            "label": LABELS[0],
        }
    )
    ours, reference, stats = readouts(
        base, a1["04"] / "member", frame, out / "anchors", a1["00"] / "source.json", data
    )
    error = float(
        np.linalg.norm(ours["fp16"] - reference) / max(float(np.linalg.norm(reference)), 1e-12)
    )
    peak = max(s["peak_reserved_bytes"] for s in stats.values()) / 2**30
    result = {"reference_error": error, "peak_reserved_gib": peak, "readouts": stats}
    write_json_new(out / "probe.json", result)
    if (
        error > cfg["gates"]["probe_reference_error"]
        or peak > cfg["gates"]["probe_peak_reserved_gib"]
    ):
        raise ContractError("S1 probe exceeded the preregistered parity or memory gate")


def sources_stage(cfg: dict[str, Any], out: Path) -> None:
    from . import extra_sources

    registry_path = ROOT / cfg["pins"]["sources"]
    registry = extra_sources.validate_registry(read(registry_path))
    fetched = extra_sources.replay_files(registry, out / "files")
    pin = cfg["proxy"]
    native = out / "proxy" / pin["file"]
    extra_sources.download(pin["dataset"], pin["version"], pin["file"], native, pin["bytes"])
    if native.stat().st_size != pin["bytes"] or file_sha256(native) != pin["sha256"]:
        raise ContractError("native yardstick SHA-256 differs from the pin")
    write_json_new(
        out / "sources.json",
        {
            "fetched": fetched,
            "registry": file_sha256(registry_path),
            "native_proxy": {"file": pin["file"], "sha256": pin["sha256"]},
        },
    )


POOL_SCHEMA = [
    "row_key",
    "text_sha256",
    "text",
    "label",
    "family",
    "word_count",
    "source_dataset",
    "source_file",
    "source_version",
    "source_license",
    "license_basis",
    "prompt_group",
    "tier",
    "gen_route",
    "gen_served_model",
    "served_model_variant",
    "gen_reasoning",
    "gen_date",
    "date_basis",
    "flag_kb_proxy",
    "flag_kb_proxy_after_ruling",
]


def d1_rows(new: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
    """Net-new audit rows in the locked pool schema, so the A1 sampler and trainer apply."""
    from .pool import family

    frame = pd.DataFrame(
        {
            "row_key": new.row_key,
            "text_sha256": new.row_key,
            "text": new.text,
            "label": new.label,
            "family": new.label.map(family),
            "word_count": new.text.str.split().str.len(),
            "source_dataset": new.source_dataset,
            "source_file": new.source_file,
            "source_version": new.source_version,
            "source_license": new.source_dataset.map(lambda r: metadata[r]["license"]),
            "license_basis": "public_metadata",
            "prompt_group": new.pool_prompt_group,
            "tier": new.tier,
            "gen_route": new.gen_route,
            "gen_served_model": new.gen_served_model,
            "served_model_variant": new.served_model_variant.astype(bool),
            "gen_reasoning": new.gen_reasoning,
            "gen_date": new.gen_date.str[:10],
            "date_basis": new.date_basis,
            "flag_kb_proxy": new.flag_kb_proxy.astype(bool),
            "flag_kb_proxy_after_ruling": new.flag_kb_proxy_after_ruling.astype(bool),
        }
    )
    return frame[POOL_SCHEMA]


def family_caps(counts: dict[str, int], ratio: float, ceiling: int) -> dict[str, int]:
    """Per-class cap: no sibling may outnumber the family's smallest class by more than
    ``ratio``, and no class exceeds ``ceiling``. Single-class families keep their rows."""
    smallest: dict[str, int] = {}
    for label, n in counts.items():
        family_name = label.split("-")[0]
        smallest[family_name] = min(smallest.get(family_name, n), n)
    return {
        label: int(min(n, ratio * smallest[label.split("-")[0]], ceiling))
        for label, n in counts.items()
    }


def d1_sample(
    merged: pd.DataFrame,
    cfg_d1: dict[str, Any],
    a1_cap: int,
    seed: int,
    seconds_per_row: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The preregistered D1 sample; falls back to A1's cap when the projection is too long."""
    from .pool import sample_pool

    if cfg_d1["sampling"] not in {"a1_cap", "family_balanced"}:
        raise ContractError("unknown D1 sampling rule")
    capped = sample_pool(merged, a1_cap, seed)
    record: dict[str, Any] = {"sampling": "a1_cap", "fallback": False, "a1_cap": a1_cap}
    if cfg_d1["sampling"] == "a1_cap":
        return capped, record | {"projected_stage1_hours": len(capped) * seconds_per_row / 3600}
    caps = family_caps(
        merged.label.value_counts().to_dict(),
        cfg_d1["sibling_ratio"],
        cfg_d1["max_rows_per_class"],
    )
    parts = [sample_pool(merged.loc[merged.label == label], caps[label], seed) for label in caps]
    sample = pd.concat(parts).sort_values("text_sha256").reset_index(drop=True)
    hours = len(sample) * seconds_per_row / 3600
    if hours > cfg_d1["max_projected_stage1_hours"]:
        projected = len(capped) * seconds_per_row / 3600
        return capped, record | {
            "fallback": True,
            "rejected_projected_hours": hours,
            "projected_stage1_hours": projected,
        }
    return sample, {
        "sampling": "family_balanced",
        "fallback": False,
        "caps": {label: caps[label] for label in sorted(caps)},
        "projected_stage1_hours": hours,
    }


def a1_seconds_per_row(a1: dict[str, Path]) -> float:
    """A1's measured stage-1 seconds per sampled row, corrected for a resumed run."""
    timing = read(a1["04"] / "timing.json")
    rows = len(pd.read_parquet(a1["03"] / "stage1_sample.parquet", columns=["row_key"]))
    trained = (timing["global_step"] - timing["resumed_step"]) / timing["global_step"]
    if rows == 0 or not 0 < trained <= 1:
        raise ContractError("A1 stage-1 timing cannot be projected")
    return float(timing["seconds"]) / (rows * trained)


def data_stage(
    cfg: dict[str, Any], a1: dict[str, Path], data: Path, sources: Path, out: Path
) -> None:
    from .extra_sources import run_audit

    a1_cfg = load_a1()
    projection = run_audit(
        ROOT / cfg["pins"]["sources"],
        sources / "files",
        a1["02"],
        a1["03"] / "pool_rows.parquet",
        data,
        out / "audit",
        a1_cfg,
        search=False,
    )
    committed = read(ROOT / cfg["pins"]["data_audit_report"])
    if projection["net_new.json"] != committed:
        raise ContractError("net-new audit differs from the committed report; inputs drifted")
    pool = pd.read_parquet(a1["03"] / "pool_rows.parquet")
    new = pd.read_parquet(out / "audit/net_new_rows.parquet")
    metadata = read(out / "audit/source_metadata_live.json")
    merged = pd.concat([pool[POOL_SCHEMA], d1_rows(new, metadata)], ignore_index=True)
    if not merged.row_key.is_unique:
        raise ContractError("net-new rows overlap the locked pool")
    cap = read(a1["01"] / "smoke.json")["per_class_cap"]
    sample, sampling = d1_sample(merged, cfg["d1"], cap, a1_cfg["seed"], a1_seconds_per_row(a1))
    write_parquet_new(out / "d1_pool_rows.parquet", merged)
    write_parquet_new(out / "d1_stage1_sample.parquet", sample)
    recall = read(a1["08"] / "evaluation.json")["arms"]["S2"]["per_class"]
    weak = sorted(k for k, v in recall.items() if v["recall"] < cfg["gates"]["d1_weak_recall"])
    weak_rows = sum(committed["rows_by_class"][k] for k in weak)
    gate = "pass" if weak_rows >= cfg["gates"]["d1_min_weak_class_rows"] else "fail"
    write_json_new(
        out / "d1.json",
        {
            "gate": gate,
            "weak_classes": weak,
            "weak_class_net_new_rows": weak_rows,
            "d1_pool_rows": len(merged),
            "d1_sample_rows": len(sample),
            "d1_sample_by_class": {k: int(v) for k, v in sample.label.value_counts().items()},
            **sampling,
        },
    )


def _gate(paths: dict[str, Path]) -> bool:
    return read(paths["03"] / "d1.json")["gate"] == "pass"


def d1_stage1(
    a1: dict[str, Path], paths: dict[str, Path], base: Path, out: Path, previous: list[Path]
) -> None:
    from .train import fit, latest_checkpoint

    if not _gate(paths):
        write_json_new(out / "skipped.json", {"reason": "net-new weak-class rows below gate"})
        return
    prior = None
    for attempt in previous:
        try:
            prior = latest_checkpoint(attempt / "member")
            break
        except ValueError:
            continue
    frame = pd.read_parquet(paths["03"] / "d1_stage1_sample.parquet")
    budget = read(a1["01"] / "smoke.json")["token_budget"]
    result = fit(base, frame, load_a1(), "stage1", out / "member", budget, resume=prior)
    write_json_new(out / "timing.json", result)


def d1_stage2(
    a1: dict[str, Path],
    paths: dict[str, Path],
    base: Path,
    data: Path,
    out: Path,
    previous: list[Path],
) -> None:
    from .stages import fold_fit, prediction_file

    if not _gate(paths):
        write_json_new(out / "skipped.json", {"reason": "net-new weak-class rows below gate"})
        return
    cfg = load_a1()
    frame = official(data)
    member = paths["04"] / "member"
    (out / "s1").mkdir()
    prediction_file(base, member, frame, cfg, out / "s1/pred.npz")
    budget = read(a1["01"] / "smoke.json")["token_budget"]
    fold_fit(base, frame, cfg, out, previous, "stage2", budget, member)


def swap_logp(base: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Exchange the base scores of the old and the new decision, so argmax equals ``new``."""
    out = base.copy()
    old = base.argmax(1)
    rows = np.flatnonzero(new != old)
    out[rows, old[rows]], out[rows, new[rows]] = base[rows, new[rows]], base[rows, old[rows]]
    return out


def _mixture(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    z = 0.5 * (a + b)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def evaluation_stage(
    cfg: dict[str, Any],
    a1: dict[str, Path],
    paths: dict[str, Path],
    data: Path,
    out: Path,
    commit: str,
) -> None:
    """Old data and method, new data only, new method only, both; then the preregistered pick."""
    from .metrics import compare, score
    from .native_proxy import composite, load_native, member_diagnostics
    from .stages import load_predictions

    frame = official(data)
    y = np.array([LABELS.index(label) for label in frame.label])
    groups, folds = frame.prompt_group.to_numpy(), frame.fold.to_numpy()
    words = frame.text.str.split().str.len().to_numpy()
    texts = frame.text.tolist()
    n = cfg["evaluation"]["bootstrap_resamples"]
    pin = cfg["proxy"]
    native = load_native(paths["02"] / "proxy" / pin["file"], frame, pin)
    members = {
        "D0": (
            a1["05"] / "pred.npz",
            [a1["06"] / f"f{i}/pred.npz" for i in range(5)],
            a1["04"] / "member",
        )
    }
    if not (paths["05"] / "skipped.json").exists():
        members["D1"] = (
            paths["05"] / "s1/pred.npz",
            [paths["05"] / f"f{i}/pred.npz" for i in range(5)],
            paths["04"] / "member",
        )
    arms, nested, inputs = {}, {}, {}
    for data_arm, (s1_path, s2_paths, _) in members.items():
        s1 = load_predictions([s1_path], frame)[0]
        s2 = load_predictions(s2_paths, frame)[0]
        inputs[data_arm] = (s2, s1)
        nested[data_arm] = crj.nested_evaluation(
            s2, s1, y, folds, groups, texts, cfg["crj"], repeats=n
        )
        arms[f"{data_arm}M0"] = s2
        arms[f"{data_arm}M1"] = swap_logp(s2, nested[data_arm]["predictions"])
        arms[f"{data_arm}_mixture_diagnostic"] = _mixture(s1, s2)
        arms[f"{data_arm}_s1_diagnostic"] = s1
        arms[f"{data_arm}_composite_diagnostic"] = composite(native, s2, pin["native_share"])
    arms["native_diagnostic"] = native
    proxy = member_diagnostics(
        native,
        {arm: s2 for arm, (s2, _) in inputs.items()},
        y,
        groups,
        folds,
        pin["native_share"],
        pin["member_shares"],
        repeats=n,
    )
    scores = {arm: score(y, lp, groups, folds, words, n) for arm, lp in arms.items()}
    pairs = [
        ("D0M1", "D0M0"),
        ("D1M0", "D0M0"),
        ("D1M1", "D0M0"),
        ("D1M1", "D1M0"),
        ("D0_mixture_diagnostic", "D0M0"),
    ]
    comparisons = {
        f"{a}_minus_{b}": compare(y, arms[a].argmax(1), arms[b].argmax(1), groups, n)
        for a, b in pairs
        if a in arms and b in arms
    }
    gates = cfg["gates"]
    member = "D0"
    if "D1M0_minus_D0M0" in comparisons:
        d = comparisons["D1M0_minus_D0M0"]
        if (
            d["delta"] >= gates["d1_member_min_delta"]
            and d["fraction_positive"] >= gates["d1_member_min_positive_fraction"]
            and proxy["composite_D1_minus_D0"]["delta"] >= gates["d1_member_min_composite_delta"]
        ):
            member = "D1"
    chosen = nested[member]
    gain = chosen["counts"]["fixed"] - chosen["counts"]["broken"]
    crj_ok = (
        gain >= gates["crj_min_nested_net_fixes"]
        and chosen["comparison"]["delta"] > 0
        and chosen["comparison"]["fraction_positive"] >= gates["crj_min_positive_fraction"]
    )
    s2, s1 = inputs[member]
    rules = crj.fit_rules(s2, s1, y, np.arange(len(y)), texts, cfg["crj"]) if crj_ok else []
    crj_ok = crj_ok and bool(rules)
    decision = "withdraw" if member == "D0" and not crj_ok else "submit_after_c1_scores"
    provenance = {
        "git_commit": commit,
        "config_sha256": file_sha256(CONFIG),
        "a1_commit": cfg["pins"]["a1_commit"],
        "member": member,
    }
    write_json_new(out / "crj_rules.json", crj.rules_document(rules, cfg["crj"], provenance))
    write_json_new(
        out / "evaluation.json",
        {
            "arms": scores,
            "comparisons": comparisons,
            "nested": {
                k: {key: v[key] for key in v if key != "predictions"} for k, v in nested.items()
            },
            "proxy": proxy,
        },
    )
    write_json_new(
        out / "decision.json",
        {
            "decision": decision,
            "member": member,
            "crj_enabled": crj_ok,
            "rules": len(rules),
            "evidence_member": str(members[member][2]),
            "d1_trained": "D1" in members,
            "composite_d1_minus_d0": proxy.get("composite_D1_minus_D0", {}).get("delta"),
        },
    )


def export_s1(member: Path, dest: Path, base: Path, provenance: dict[str, str]) -> Path:
    """The pool-only evidence member in the V31 layout, named ``q8pool_s1``."""
    from .crj_bridge import S1_MEMBER
    from .package import _backbone_modules, _validate_weights
    from .v31_bridge import LAYERS

    _validate_weights(member, _backbone_modules(base))
    target = dest / S1_MEMBER
    (target / "adapter").mkdir(parents=True)
    for name in ("adapter/adapter_model.safetensors", "heads.safetensors"):
        shutil.copyfile(member / name, target / name)
    config = read(member / "adapter/adapter_config.json")
    config["base_model_name_or_path"] = "Qwen/Qwen3-8B-Base"
    write_json_new(target / "adapter/adapter_config.json", config)
    cfg = dict(keep=24, layers=LAYERS, max_len=384, eos_id=None, no_final_norm=False)
    write_json_new(target / "meta.json", {"cfg": cfg, "labels": list(LABELS), **provenance})
    return target


def extra_notice(data_stage_output: Path) -> str:
    """Attribution lines for every source that contributed net-new rows."""
    accepted = read(data_stage_output / "audit/accepted.json")
    lines = ["", "## Net-new sources (opus085 audit)", ""]
    lines += [
        f"- {ref} ({rec['license']}). [Dataset version {rec['version']}]({rec['attribution']})"
        for ref, rec in sorted(accepted.items())
    ]
    return "\n".join(lines) + "\n"


def package_stage(
    cfg: dict[str, Any],
    a1: dict[str, Path],
    paths: dict[str, Path],
    base: Path,
    data: Path,
    out: Path,
    commit: str,
) -> None:
    from .crj_bridge import validate_crj_entries, verify_crj_package
    from .package import ANCHORS, package_member, reference_predict
    from .v31_bridge import extract_scripts

    decision = read(paths["06"] / "decision.json")
    record: dict[str, Any] = {"decision": decision["decision"]}
    if decision["decision"] == "withdraw":
        write_json_new(out / "skipped.json", {"reason": "CRJ and D1 gates failed: C3 equals C1"})
        write_json_new(out / "package.json", record)
        return
    frame = official(data)
    fold0 = frame.loc[frame.fold == 0].reset_index(drop=True)
    provenance = {
        "git_commit": commit,
        "config_sha256": file_sha256(CONFIG),
        "a1_commit": cfg["pins"]["a1_commit"],
    }
    notice = (a1["03"] / "audit/NOTICE.md").read_text()
    if decision["member"] == "D1":
        notice += extra_notice(paths["03"])
    if decision["crj_enabled"]:
        dataset = out / "crj_dataset"
        s1 = export_s1(Path(decision["evidence_member"]), dataset, base, provenance)
        ours, reference, stats = readouts(
            base, s1, fold0, out / "s1-parity", a1["00"] / "source.json", data
        )
        record["s1_parity"] = parity(ours, reference, cfg["gates"]) | {"readouts": stats}
        anchors = pd.DataFrame({"id": [f"crjanchor{i}" for i in range(3)], "text": ANCHORS})
        scripts = out / "v31_source"
        extract_scripts(a1["00"] / "source.json", scripts)
        expected = reference_predict(scripts, base, [s1], data, anchors, out / "s1-anchor")
        (dataset / "anchors").mkdir()
        anchors.to_csv(dataset / "anchors/test.csv", index=False)
        write_json_new(
            dataset / "anchors/expected_logits.json",
            {"ids": anchors.id.tolist(), "labels": list(LABELS), "logits": expected.tolist()},
        )
        shutil.copyfile(paths["06"] / "crj_rules.json", dataset / "crj_rules.json")
        (dataset / "NOTICE.md").write_text(
            "# q8pool_s1 and CRJ rules\n\nQwen3-8B-Base, Apache License 2.0. "
            "[Model card](https://huggingface.co/Qwen/Qwen3-8B-Base).\n\n"
            "Rules are fitted on Name That LLM official training data, CC BY-SA 4.0. "
            "[Competition data](https://www.kaggle.com/competitions/name-that-llm/data).\n\n"
            + notice,
            encoding="utf-8",
        )
        entries = {
            name: {"bytes": (dataset / name).stat().st_size, "sha256": digest}
            for name, digest in directory_hashes(dataset).items()
        }
        validate_crj_entries(entries)
        write_json_new(dataset / "MANIFEST.json", entries)
        verify_crj_package(dataset, file_sha256(dataset / "MANIFEST.json"))
        shutil.copyfile(dataset / "MANIFEST.json", out / "crj_package_manifest.json")
        record["crj_dataset"] = str(dataset)
    if decision["member"] == "D1":
        members = [paths["05"] / name / "member" for name in ("f0", "f1", "f2", "f3", "f4", "full")]
        ours, _, stats = readouts(
            base, members[0], fold0, out / "d1-parity", a1["00"] / "source.json", data
        )
        record["d1_parity"] = package_member(
            out / "d1_member",
            a1["00"] / "source.json",
            base,
            members,
            data,
            fold0,
            ours["fp16"],
            ours["bf16"],
            {
                "git_commit": commit,
                "config_sha256": file_sha256(ROOT / "configs/member_q8pool_v1.toml"),
                "data_lock_sha256": file_sha256(ROOT / cfg["pins"]["sources"]),
            },
            notice,
        ) | {"readouts": stats}
        record["d1_dataset"] = str(out / "d1_member/kaggle_dataset")
    write_json_new(out / "package.json", record)


def report_stage(
    cfg: dict[str, Any], paths: dict[str, Path], job: dict[str, Any], out: Path
) -> None:
    from .crj_report import publish_crj
    from .stages import env_versions

    evaluation = read(paths["06"] / "evaluation.json")
    decision = read(paths["06"] / "decision.json")
    fields = ("ci95", "per_fold", "family_balanced_accuracy", "oracle_sibling_balanced_accuracy")
    arms = {
        arm: {
            "balanced_accuracy": v["balanced_accuracy"],
            **{f: v[f] for f in fields},
            "per_class_recall": {k: c["recall"] for k, c in v["per_class"].items()},
        }
        for arm, v in evaluation["arms"].items()
    }
    pin = cfg["proxy"]
    proxy = evaluation["proxy"]
    summary_proxy = {
        "source": f"{pin['dataset']} v{pin['version']} ({pin['license']})",
        "caveat": "folds inferred and scores calibrated with true prompt groups by the publisher",
        "native_balanced_accuracy": proxy["native_balanced_accuracy"],
        "members": proxy["members"],
    }
    if "composite_D1_minus_D0" in proxy:
        summary_proxy["composite_D1_minus_D0"] = proxy["composite_D1_minus_D0"]
    d1_member = evaluation["comparisons"].get("D1M0_minus_D0M0")
    d1_composite = "not_run"
    if decision["d1_trained"] and d1_member is not None:
        gates = cfg["gates"]
        passed = proxy["composite_D1_minus_D0"]["delta"] >= gates["d1_member_min_composite_delta"]
        d1_composite = "pass" if passed else "fail"
    summary = {
        "commit": job["commit"],
        "a1_commit": cfg["pins"]["a1_commit"],
        "config_sha256": file_sha256(CONFIG),
        "fold_sha256": cfg["pins"]["folds_digest"],
        "arms": arms,
        "crj": {
            k: {
                "counts": v["counts"],
                "comparison": v["comparison"],
                "recall_delta": v["recall_delta"],
                "rules_per_fold": {f: len(r) for f, r in v["rules_per_fold"].items()},
            }
            for k, v in evaluation["nested"].items()
        }
        | {"comparisons": evaluation["comparisons"]},
        "proxy": summary_proxy,
        "decision": decision["decision"],
        "gates": {
            "data_replay": "pass",
            "d1_data": read(paths["03"] / "d1.json")["gate"],
            "d1_member": "pass"
            if decision["member"] == "D1"
            else ("fail" if decision["d1_trained"] else "not_run"),
            "d1_composite": d1_composite,
            "crj": "pass" if decision["crj_enabled"] else "fail",
            "probe": "pass",
            "package": "not_run" if decision["decision"] == "withdraw" else "pass",
        },
        "resources": job["resources"],
        "versions": env_versions(),
    }
    documents = {
        "summary.json": summary,
        "crj_rules.json": read(paths["06"] / "crj_rules.json"),
        "data_audit_net_new.json": read(paths["03"] / "audit/net_new.json"),
    }
    if (paths["07"] / "crj_package_manifest.json").is_file():
        documents["package_manifest.json"] = read(paths["07"] / "crj_package_manifest.json")
    publish_crj(out / "public", documents)


def run(job: dict[str, Any]) -> None:
    cfg = load()
    stage = job["stage"]
    out = Path(job["output"])
    paths = {k: Path(v) for k, v in job["inputs"].items()}
    data, base = Path(job["official_csv"]), Path(job["base"])
    previous = [Path(p) for p in job["previous"]]
    a1 = a1_outputs(Path(job["a1_root"]), cfg)
    if stage == "00":
        preflight(cfg, a1, data, out)
    elif stage == "01":
        probe(cfg, a1, base, data, out)
    elif stage == "02":
        sources_stage(cfg, out)
    elif stage == "03":
        data_stage(cfg, a1, data, paths["02"], out)
    elif stage == "04":
        d1_stage1(a1, paths, base, out, previous)
    elif stage == "05":
        d1_stage2(a1, paths, base, data, out, previous)
    elif stage == "06":
        evaluation_stage(cfg, a1, paths, data, out, job["commit"])
    elif stage == "07":
        package_stage(cfg, a1, paths, base, data, out, job["commit"])
    elif stage == "08":
        report_stage(cfg, paths, job, out)
    else:
        raise ContractError("unknown CRJ stage")


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "own-predict":
        own_predict(read(Path(sys.argv[2])))
        return
    job = read(Path(sys.argv[1]))
    gpu = job["stage"] in {"01", "04", "05", "07"}
    start = time.monotonic()
    cuda: Any = None
    if gpu:
        import torch

        cuda = torch.cuda
        cuda.reset_peak_memory_stats()
    try:
        run(job)
    finally:
        out = Path(job["output"])
        timings = [read(p) for p in out.glob("*/timing.json")]
        if (out / "timing.json").is_file():
            timings.append(read(out / "timing.json"))
        write_json_new(
            out.parent / "resources.json",
            {
                "seconds": time.monotonic() - start,
                "peak_allocated_bytes": max(
                    [cuda.max_memory_allocated() if cuda else 0]
                    + [t.get("peak_allocated_bytes", 0) for t in timings]
                ),
                "peak_reserved_bytes": max(
                    [cuda.max_memory_reserved() if cuda else 0]
                    + [t.get("peak_reserved_bytes", 0) for t in timings]
                ),
                "tokens_per_second": sum(t.get("tokens_per_second", 0.0) for t in timings)
                / max(1, len(timings)),
            },
        )


if __name__ == "__main__":
    main()
