"""Build the private C3 notebook: the reviewed C1 patch plus a closable re-judge stage.

C3 keeps every C1 cell byte for byte and inserts three cells: the CRJ asset check, the
pool-only S1 readout through the pinned V31 ``infer.py``, and the re-judge after the final V31
post-processing. Any readout or alignment failure falls back to the C1 submission.
"""

import hashlib
import inspect
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from ntl_baseline.artifacts import write_json_new
from ntl_baseline.data import file_sha256

from . import crj
from .v31_bridge import (
    _cell,
    _document,
    _index,
    _source,
    check_members,
    read_manifest,
    reference_command,
    verify_manifest,
)
from .v31_bridge import patch as patch_c1

S1_MEMBER = "q8pool_s1"
POST_MARKER = "refined_lp = post_model.predict_log_probability("
CRJ_FILES = (
    "NOTICE.md",
    "anchors/test.csv",
    "anchors/expected_logits.json",
    "crj_rules.json",
    f"{S1_MEMBER}/adapter/adapter_config.json",
    f"{S1_MEMBER}/adapter/adapter_model.safetensors",
    f"{S1_MEMBER}/heads.safetensors",
    f"{S1_MEMBER}/meta.json",
)


# Embedded into the Kaggle runtime, like the C1 manifest helpers.
def validate_crj_entries(entries: dict[str, dict]) -> dict[str, dict]:
    """The CRJ package must hold exactly the S1 member, its anchors and the rule file."""
    if not isinstance(entries, dict) or set(entries) != set(CRJ_FILES):
        raise ValueError("Unexpected CRJ package file set")
    for record in entries.values():
        if (
            not isinstance(record, dict)
            or set(record) != {"bytes", "sha256"}
            or type(record["bytes"]) is not int
            or record["bytes"] <= 0
            or not re.fullmatch(r"[a-f0-9]{64}", str(record["sha256"]))
        ):
            raise ValueError("Invalid CRJ manifest record")
    return entries


def verify_crj_package(root: Path, digest: str) -> None:
    manifest = root / "MANIFEST.json"
    if not manifest.is_file() or file_sha256(manifest) != digest:
        raise ValueError("CRJ MANIFEST.json SHA-256 mismatch")
    entries = validate_crj_entries(json.loads(manifest.read_text(encoding="utf-8")))
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(entries) | {"MANIFEST.json"}:
        raise ValueError("Unexpected CRJ package file set")
    for name, info in entries.items():
        path = root / name
        if path.stat().st_size != info["bytes"] or file_sha256(path) != info["sha256"]:
            raise ValueError(f"CRJ payload mismatch: {name}")


# Embedded into the crj-apply cell. The C1 file is only ever replaced by a complete copy.
def replace_submission(result: pd.DataFrame, out_path: str | Path) -> None:
    """Write beside ``out_path``, read the copy back, fsync it, then rename it over the file."""
    target = Path(out_path)
    handle, name = tempfile.mkstemp(
        dir=target.parent, prefix="." + target.name + ".", suffix=".crj-tmp"
    )
    os.close(handle)
    temporary = Path(name)
    try:
        result.to_parquet(temporary, index=False)
        written = pd.read_parquet(temporary)
        if (
            list(written.columns) != ["id", "model"]
            or len(written) != len(result)
            or written.id.astype(str).tolist() != result.id.astype(str).tolist()
            or written.model.tolist() != result.model.tolist()
        ):
            raise ValueError("re-judged submission did not read back intact")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def _asset_cell(handle: str, version: int, digest: str) -> str:
    owner, slug = handle.split("/")
    return f'''from pathlib import Path
import hashlib
import json
import re
CRJ_ENABLED = True  # kill switch: False keeps the C1 submission unchanged
CRJ_FILES = {CRJ_FILES!r}
S1_MEMBER = {S1_MEMBER!r}
{inspect.getsource(file_sha256)}
{inspect.getsource(validate_crj_entries)}
{inspect.getsource(verify_crj_package)}
# Fixed Kaggle attachment: {handle}/versions/{version}
roots = [Path("/kaggle/input/{slug}"), Path("/kaggle/input/datasets/{owner}/{slug}"),
         Path("/kaggle/input/datasets/{owner}/{slug}/versions/{version}")]
roots = {{p.resolve() for p in roots if (p / "MANIFEST.json").is_file()}}
if len(roots) != 1:
    raise ValueError("Expected one fixed CRJ package mount")
CRJ_ROOT = roots.pop()
verify_crj_package(CRJ_ROOT, "{digest}")
AS1 = [str(CRJ_ROOT / S1_MEMBER)]
CRJ_RULES_DOC = json.loads((CRJ_ROOT / "crj_rules.json").read_text())
CRJ_STATUS = "pending"
print("CRJ rules", len(CRJ_RULES_DOC["rules"]), "enabled", CRJ_ENABLED)
'''


def _readout_cell() -> str:
    return f"""from pathlib import Path
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd

{inspect.getsource(reference_command)}
{inspect.getsource(check_members)}
def crj_readout(test_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = list(map(Path, AS1))
    cmd = reference_command(Path("infer.py"), Path(B8), paths, test_dir, out_dir, sys.executable)
    with (out_dir / "readout.log").open("w") as log:
        env = dict(os.environ, NTL_PIPE_WORKERS="1", HF_HUB_OFFLINE="1")
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    if code:
        raise RuntimeError("S1 readout exited with status " + str(code))
    check_members((out_dir / "readout.log").read_text().splitlines(), paths)
    return np.load(out_dir / "logits.npz", allow_pickle=False)

CRJ_S1_PATH = None
if CRJ_ENABLED:
    try:
        work = Path("/kaggle/temp/crj")
        anchor_dir = work / "anchor-data"
        anchor_dir.mkdir(parents=True, exist_ok=True)
        for name, target in (("train.csv", Path(DATA) / "train.csv"),
                             ("test.csv", CRJ_ROOT / "anchors/test.csv")):
            if not (anchor_dir / name).exists():
                (anchor_dir / name).symlink_to(target)
        expected = json.loads((CRJ_ROOT / "anchors/expected_logits.json").read_text())
        with crj_readout(anchor_dir, work / "anchor") as got:
            values, reference = got["logits"], np.array(expected["logits"])
            if (got["ids"].tolist() != expected["ids"] or values.shape != reference.shape
                    or not np.isfinite(values).all()
                    or np.abs(values - reference).max() > 0.05
                    or not np.array_equal(values.argmax(1), reference.argmax(1))):
                raise ValueError("S1 anchor differs from the locked server result")
        test_ids = pd.read_csv(os.path.join(DATA, "test.csv"), dtype={{"id": str}}).id.tolist()
        with crj_readout(Path(DATA), work / "test") as got:
            if (got["ids"].astype(str).tolist() != test_ids
                    or got["labels"].tolist() != CRJ_RULES_DOC["labels"]
                    or not np.isfinite(got["logits"]).all()):
                raise ValueError("S1 test readout is misaligned")
        CRJ_S1_PATH = work / "test/logits.npz"
        CRJ_STATUS = "readout_ok"
    except Exception as error:  # the C1 path stays intact
        CRJ_STATUS = "readout_failed: " + type(error).__name__
print("CRJ", CRJ_STATUS)
"""


def _apply_cell() -> str:
    return f"""from pathlib import Path
from types import SimpleNamespace
import math
import os
import tempfile
import numpy as np
import pandas as pd

LABELS = tuple(CRJ_RULES_DOC["labels"])
SPACED_ALLOWED = {crj.SPACED_ALLOWED!r}
ContractError = ValueError
{inspect.getsource(crj.typography_allows)}
{inspect.getsource(crj.apply_rules)}
{inspect.getsource(replace_submission)}
def crj_rules(document):
    rules = []
    for item in document["rules"]:
        if (set(item) != {{"source", "target", "threshold"}} or item["source"] not in LABELS
                or item["target"] not in LABELS or item["source"] == item["target"]
                or not math.isfinite(float(item["threshold"]))):
            raise ValueError("invalid CRJ rule")
        rules.append(SimpleNamespace(**item))
    return rules

def crj_apply(out_path, refined, texts, ids, s1_path):
    current = pd.read_parquet(out_path)
    if current.id.astype(str).tolist() != list(ids) or list(current.columns) != ["id", "model"]:
        raise ValueError("submission order differs from the re-judge inputs")
    with np.load(s1_path, allow_pickle=False) as s1:
        if s1["ids"].astype(str).tolist() != list(ids):
            raise ValueError("S1 readout order differs from the submission")
        evidence = s1["logits"]
    index = {{label: i for i, label in enumerate(LABELS)}}
    pred = np.array([index[m] for m in current.model], dtype=np.int64)
    glm = np.isin(current.model.to_numpy(), ["glm-5.3", "glm-5.3-flash"])
    new, fired, status = apply_rules(pred, refined, evidence, list(texts), crj_rules(CRJ_RULES_DOC),
                                     protected=glm,
                                     max_fraction=CRJ_RULES_DOC["max_change_fraction"])
    result = pd.DataFrame({{"id": current.id, "model": [LABELS[i] for i in new]}})
    assert result.model.isin(LABELS).all() and result.id.is_unique and len(result) == len(current)
    return result, int(fired.sum()), status

if CRJ_ENABLED and not FAST_COMMIT and CRJ_STATUS == "readout_ok":
    try:
        if list(labels) != list(LABELS) or refined_lp.shape != (len(query_df), len(LABELS)):
            raise ValueError("post-processing logits are not in label order")
        result, changed, status = crj_apply(OUT, refined_lp, query_df.text.fillna("").astype(str),
                                            query_df.id.astype(str).tolist(), CRJ_S1_PATH)
        if status == "applied":
            replace_submission(result, OUT)
        CRJ_STATUS = f"{{status}}: {{changed}} rows"
    except Exception as error:
        CRJ_STATUS = "apply_failed: " + type(error).__name__
elif CRJ_ENABLED and FAST_COMMIT and CRJ_STATUS == "readout_ok":
    with np.load(CRJ_S1_PATH, allow_pickle=False) as s1:
        logits = s1["logits"]
    _, fired, status = apply_rules(logits.argmax(1), logits, logits, ["smoke"] * len(logits),
                                   crj_rules(CRJ_RULES_DOC), max_fraction=1.0)
    CRJ_STATUS = f"smoke {{status}}: {{int(fired.sum())}} rows"
print("CRJ", CRJ_STATUS)
"""


def patch(
    original: dict[str, Any],
    c1: tuple[str, int, str],
    crj_package: tuple[str, int, str],
) -> tuple[dict[str, Any], str]:
    """C1 first, then insert the CRJ cells. Every C1 cell must survive unchanged."""
    handle, version, digest = crj_package
    if (
        not re.fullmatch(r"[a-z0-9-]+/[a-z0-9-]+", handle)
        or type(version) is not int
        or version < 1
    ):
        raise ValueError("Invalid CRJ package handle or version")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid CRJ manifest digest")
    document, c1_evidence = patch_c1(original, "C1", *c1)
    cells = document["cells"]
    sources = [_source(cell) for cell in cells]
    asset = [i for i, cell in enumerate(cells) if cell.get("id") == "q8pool-asset"]
    anchor = [i for i, cell in enumerate(cells) if cell.get("id") == "q8pool-anchor"]
    post = _index(sources, POST_MARKER)
    if len(asset) != 1 or len(anchor) != 1 or not asset[0] < anchor[0] < post:
        raise ValueError("Unexpected C1 cell layout for the CRJ patch")
    c1_sources = list(sources)
    cells.insert(post + 1, _cell(_apply_cell(), "crj-apply"))
    cells.insert(anchor[0] + 1, _cell(_readout_cell(), "crj-readout"))
    cells.insert(asset[0] + 1, _cell(_asset_cell(handle, version, digest), "crj-asset"))
    inserted = {"crj-asset", "crj-readout", "crj-apply"}
    kept = [_source(c) for c in cells if c.get("id") not in inserted]
    if kept != c1_sources or any(c.get("outputs") for c in cells if c["cell_type"] == "code"):
        raise ValueError("CRJ patch changed a C1 cell or kept outputs")
    lines = [
        "# V31 C3 (C1 + CRJ) cell audit",
        "",
        f"CRJ attachment {handle}/versions/{version}; manifest SHA-256 {digest}",
        "",
        "C1 cell audit follows unchanged.",
        "",
        c1_evidence,
        "| inserted cell | position | SHA-256 |",
        "|---|---:|---|",
    ]
    for j, cell in enumerate(cells):
        if cell.get("id") in inserted:
            digest_j = hashlib.sha256(_source(cell).encode()).hexdigest()
            lines.append(f"| {cell['id']} | {j} | {digest_j} |")
    return document, "\n".join(lines) + "\n"


def build(
    source: Path,
    c1_manifest: Path,
    c1: tuple[str, int],
    crj_manifest: Path,
    crj_package: tuple[str, int],
    output: Path,
) -> None:
    read_manifest(c1_manifest)
    validate_crj_entries(json.loads(crj_manifest.read_text(encoding="utf-8")))
    document, evidence = patch(
        _document(source),
        (c1[0], c1[1], file_sha256(c1_manifest)),
        (crj_package[0], crj_package[1], file_sha256(crj_manifest)),
    )
    audit = output.with_suffix(".cells.md")
    if output.exists() or audit.exists():
        raise FileExistsError("Use fresh output paths for notebook and audit")
    write_json_new(output, document)
    with audit.open("x", encoding="utf-8") as stream:
        stream.write(evidence)


__all__ = ["CRJ_FILES", "build", "patch", "verify_crj_package", "verify_manifest"]
