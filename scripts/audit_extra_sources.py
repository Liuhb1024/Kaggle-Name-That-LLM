"""Audit public sources outside the A1 lock and write candidate and accepted lists.

Network use is limited to Kaggle's anonymous public endpoints (search, dataset card, file
listing, pinned-version download). No credential file or environment token is read.
"""

import argparse
import json
from pathlib import Path

from ntl_member.config import load
from ntl_member.crj_report import publish_data_audit
from ntl_member.extra_sources import run_audit

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=ROOT / "configs/crj_sources_v1.json")
    parser.add_argument("--data-root", type=Path, required=True, help="pinned source files")
    parser.add_argument("--d0-download", type=Path, required=True, help="A1 stage 02 output")
    parser.add_argument("--d0-pool-rows", type=Path, required=True, help="A1 pool_rows.parquet")
    parser.add_argument("--official", type=Path, default=ROOT / "data/raw/name-that-llm/train.csv")
    parser.add_argument("--out", type=Path, required=True, help="new private output directory")
    parser.add_argument("--public", type=Path, help="optional aggregate report directory")
    parser.add_argument("--no-search", action="store_true")
    args = parser.parse_args()
    private = (ROOT / "artifacts").resolve()
    for path in (args.data_root, args.out):
        if not path.resolve().is_relative_to(private):
            parser.error("source files and private outputs must stay inside artifacts/")
    projection = run_audit(
        args.registry,
        args.data_root,
        args.d0_download,
        args.d0_pool_rows,
        args.official,
        args.out,
        load(),
        search=not args.no_search,
    )
    if args.public:
        publish_data_audit(args.public, projection)
    tables = projection["net_new.json"]
    print(json.dumps({"rows_by_class": tables["rows_by_class"], "gaps": tables["gaps"]}, indent=1))


if __name__ == "__main__":
    main()
