"""Build the private C3 Kaggle Notebook (C1 plus the closable CRJ stage) under artifacts."""

import argparse
from pathlib import Path

from ntl_member.crj_bridge import build


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="pinned V31 notebook JSON")
    parser.add_argument("--member-manifest", type=Path, required=True)
    parser.add_argument("--member-dataset", default="huabi1024/ntl-q8pool-member-v1")
    parser.add_argument("--member-version", type=int, required=True)
    parser.add_argument("--crj-manifest", type=Path, required=True)
    parser.add_argument("--crj-dataset", default="huabi1024/ntl-q8pool-crj-v1")
    parser.add_argument("--crj-version", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "artifacts/notebooks"
    target = (args.output or root / "v31-crj-c3.ipynb").resolve()
    if not target.is_relative_to(root.resolve()) or target.suffix != ".ipynb":
        parser.error("Use a new .ipynb path inside artifacts/notebooks/")
    target.parent.mkdir(parents=True, exist_ok=True)
    build(
        args.source,
        args.member_manifest,
        (args.member_dataset, args.member_version),
        args.crj_manifest,
        (args.crj_dataset, args.crj_version),
        target,
    )
    print(target)
    print(target.with_suffix(".cells.md"))


if __name__ == "__main__":
    main()
