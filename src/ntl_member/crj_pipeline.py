"""Orchestrate the opus085 CRJ candidate with verified, append-only attempt directories."""

import argparse
import fcntl
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from ntl_baseline.artifacts import directory_hashes, write_json_new
from ntl_baseline.constants import ContractError
from ntl_baseline.data import file_sha256

from .config import ROOT
from .crj_plan import NAMES, print_plan
from .pipeline import (
    digest,
    install_reports,
    log,
    read,
    resource_record,
    sampling,
    verified_stage,
    write_marker,
)
from .stages import env_versions

GPU = {"01", "04", "05", "07"}
CONFIG = ROOT / "configs/crj_v1.toml"
REPORT = ROOT / "reports/opus085-crj-v1"


def attempts(root: Path, stage: str) -> list[Path]:
    parent = root / f"{stage}-{NAMES[int(stage)]}"
    return sorted(
        (p for p in parent.glob("attempt-*") if re.fullmatch(r"attempt-[1-9][0-9]*", p.name)),
        key=lambda p: int(p.name.split("-")[-1]),
        reverse=True,
    )


def execute(args: argparse.Namespace, root: Path, lock_fd: int | None = None) -> None:
    base = ROOT / "artifacts/v31-asset-cache/models/qwen-lm/qwen-3/Transformers/8b-base/1"
    data = ROOT / "data/raw/name-that-llm/train.csv"
    a1_root = Path(args.a1_root).resolve()
    if not a1_root.is_relative_to((ROOT / "artifacts").resolve()) or a1_root == root:
        raise ContractError("the A1 run root must be a different directory inside artifacts")
    metadata = {
        "commit": args.commit,
        "config_sha256": file_sha256(CONFIG),
        "a1_root": str(a1_root),
    }
    if args.resume:
        if read(root / "run.json") != metadata:
            raise ContractError("resume needs identical commit, configuration and A1 run root")
    else:
        write_marker(root / "run.json", metadata)
    paths: dict[str, Path] = {}
    records: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for i, name in enumerate(NAMES):
        stage = f"{i:02d}"
        existing = attempts(root, stage)
        signature = digest({"run": metadata, "upstream": hashes, "stage": stage})
        completed = next((p for p in existing if (p / "completed.json").exists()), None)
        if completed:
            attempt = completed
            output = verified_stage(attempt, signature)
            log(root, f"{stage} {name} verified; using completed stage")
        else:
            number = int(existing[0].name.split("-")[1]) + 1 if existing else 1
            attempt = root / f"{stage}-{name}" / f"attempt-{number}"
            attempt.mkdir(parents=True)
            output = attempt / "output"
            output.mkdir()
            write_marker(
                attempt / "started.json",
                {
                    **metadata,
                    "signature": signature,
                    "stage": name,
                    "versions": env_versions(),
                    "resumed_from": [p.name for p in existing],
                },
            )
            job = {
                "commit": args.commit,
                "stage": stage,
                "inputs": {k: str(v) for k, v in paths.items()},
                "output": str(output),
                "base": str(base),
                "official_csv": str(data),
                "a1_root": str(a1_root),
                "resources": records,
                "previous": [
                    str(p / "output")
                    for p in existing
                    if (p / "started.json").is_file()
                    and read(p / "started.json")["signature"] == signature
                ],
            }
            write_json_new(attempt / "job.json", job)
            python = args.python if stage in GPU else sys.executable
            log(root, f"{stage} {name} running; log {attempt / 'stage.log'}")
            try:
                with (
                    (attempt / "stage.log").open("x") as stream,
                    sampling(stage in GPU, attempt / "gpu_samples.csv"),
                ):
                    subprocess.run(
                        [python, "-m", "ntl_member.crj_stages", str(attempt / "job.json")],
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                        pass_fds=(() if lock_fd is None else (lock_fd,)),
                    )
                write_marker(
                    attempt / "completed.json",
                    {"signature": signature, "outputs": directory_hashes(output)},
                )
            except BaseException as exc:
                write_json_new(
                    attempt / "failed.json", {"stage": stage, "error_type": type(exc).__name__}
                )
                log(root, f"{stage} {name} stopped; see {attempt / 'stage.log'}")
                raise
        paths[stage] = output
        hashes[stage] = digest(read(attempt / "completed.json")["outputs"])
        records[stage] = resource_record(attempt)
    install_reports(paths["08"] / "public", REPORT)
    decision = read(paths["06"] / "decision.json")
    package = read(paths["07"] / "package.json")
    if not (root / "completed.json").exists():
        write_marker(
            root / "completed.json",
            {
                **metadata,
                "stages": hashes,
                "decision": decision,
                "package": package,
                "public_report": "reports/opus085-crj-v1",
            },
        )
    log(root, f"Completed: {decision['decision']}. Report {root / 'completed.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--a1-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        parser.error("expected a full commit SHA")
    if args.dry_run:
        print_plan()
        return
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if actual != args.commit:
        parser.error("checked-out commit differs from requested SHA")
    root = args.run_root.resolve()
    private = (ROOT / "artifacts").resolve()
    if not root.is_relative_to(private) or root == private:
        parser.error("run-root must be inside artifacts")
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=args.resume)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, root, lock.fileno())


if __name__ == "__main__":
    main()
