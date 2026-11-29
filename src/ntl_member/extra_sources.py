"""Pin, normalize and audit public text sources that are absent from the A1 source lock.

Downloads use Kaggle's anonymous public endpoints through urllib. No token, cookie, netrc or
Authorization header is read or sent. Every rule records why a row is not net-new, so the
accepted list and the quarantine list can both be reproduced from the pinned files.
"""

import hashlib
import json
import os
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import SplitResult, quote, urlencode, urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from ntl_baseline.constants import LABELS, ContractError
from ntl_baseline.data import file_sha256

from .pool import MARKERS, classify_row, overlap_audit
from .sources import HANDLE, PUBLIC_HEADERS, normalize_license, safe_filename

API = "https://www.kaggle.com/api/v1"
REGISTRY_FORMAT = "ntl-extra-sources-v1"
DECISIONS = ("audit", "quarantine", "exclude", "not_text")
DOWNLOAD_HOSTS = frozenset({"www.kaggle.com", "storage.googleapis.com"})
MAX_FILE_BYTES = 256 * 1024**2
RULING_DATE = "2026-10-28"
GEMINI_SWITCH_DATE = "2026-10-08"
NORMAL = [
    "text",
    "model",
    "source_dataset",
    "source_file",
    "gen_route",
    "gen_served_model",
    "requested_model",
    "provider",
    "gen_date",
    "gen_reasoning",
    "prompt_canon",
    "prompt_group",
    "official_prompt_id",
    "lineage",
    "split",
    "flag_kb_proxy",
    "flag_kb_proxy_after_ruling",
]
Opener = Callable[..., Any]


def text_key(text: str) -> str:
    """The same normalized key as the locked pool: NFKC, lower case, single spaces."""
    normal = " ".join(unicodedata.normalize("NFKC", str(text)).lower().split())
    return hashlib.sha256(normal.encode("utf-8")).hexdigest()


def _checked_final(url: str) -> SplitResult:
    final = urlsplit(url)
    if final.scheme != "https" or final.hostname not in DOWNLOAD_HOSTS:
        raise ContractError("public download redirected outside the expected hosts")
    return final


def fetch_json(url: str, opener: Opener = urlopen) -> Any:
    with opener(Request(url, headers=PUBLIC_HEADERS), timeout=30) as response:
        _checked_final(response.geturl())
        return json.load(response)


def search_datasets(queries: list[str], pages: int, opener: Opener = urlopen) -> list[dict]:
    found: dict[str, dict] = {}
    for query in queries:
        for page in range(1, pages + 1):
            url = f"{API}/datasets/list?" + urlencode(
                {"search": query, "sortBy": "updated", "page": page}
            )
            batch = fetch_json(url, opener)
            if not isinstance(batch, list):
                raise ContractError("unexpected public search response")
            for item in batch:
                ref = item.get("ref", "")
                if HANDLE.fullmatch(ref):
                    found.setdefault(ref, item)
            if len(batch) < 20:
                break
    return [found[ref] for ref in sorted(found)]


def list_files(ref: str, version: int, opener: Opener = urlopen) -> dict[str, int]:
    if not HANDLE.fullmatch(ref) or type(version) is not int or version < 1:
        raise ContractError("invalid versioned dataset handle")
    listing = fetch_json(f"{API}/datasets/list/{ref}?datasetVersionNumber={version}", opener)
    return {f["name"]: int(f["totalBytes"]) for f in listing.get("datasetFiles", [])}


def download(
    ref: str, version: int, name: str, dest: Path, expected: int, opener: Opener = urlopen
) -> dict[str, Any]:
    """Download one file of a fixed public version, refusing redirects and size changes."""
    if not HANDLE.fullmatch(ref) or type(version) is not int or version < 1:
        raise ContractError("invalid versioned dataset handle")
    safe_filename(name)
    if type(expected) is not int or not 0 < expected <= MAX_FILE_BYTES:
        raise ContractError("unexpected public file size")
    if dest.exists():
        raise FileExistsError("download target already exists")
    url = f"{API}/datasets/download/{ref}/{quote(name)}?datasetVersionNumber={version}"
    request = Request(url, headers={"User-Agent": PUBLIC_HEADERS["User-Agent"]})
    partial = dest.with_suffix(dest.suffix + ".partial")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with opener(request, timeout=600) as response:
            final = _checked_final(response.geturl())
            payload = response.read(expected + 1)
        if len(payload) != expected:
            raise ContractError("public file size differs from the pinned listing")
        with partial.open("xb") as stream:
            stream.write(payload)
        os.link(partial, dest)
    finally:
        partial.unlink(missing_ok=True)
    return {
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "storage_path": "/".join(final.path.split("/")[:5]),
    }


def validate_registry(registry: Any) -> dict[str, Any]:
    if (
        not isinstance(registry, dict)
        or registry.get("format") != REGISTRY_FORMAT
        or not re.fullmatch(r"\d{4}-\d\d-\d\d", str(registry.get("audited_on", "")))
        or not isinstance(registry.get("sources"), dict)
    ):
        raise ContractError("unexpected extra-source registry")
    for ref, entry in registry["sources"].items():
        if (
            not HANDLE.fullmatch(ref)
            or not isinstance(entry, dict)
            or entry.get("decision") not in DECISIONS
            or type(entry.get("version")) is not int
            or entry["version"] < 1
            or not isinstance(entry.get("reason"), str)
            or not re.fullmatch(r"[a-z0-9_;]+", entry["reason"])
        ):
            raise ContractError(f"invalid registry entry for {ref}")
        if entry["decision"] in ("audit", "quarantine"):
            files = entry.get("files")
            if entry.get("adapter") not in ADAPTERS or not isinstance(files, dict) or not files:
                raise ContractError(f"audited source needs an adapter and pinned files: {ref}")
            for name, record in files.items():
                safe_filename(name)
                if (
                    "/" in name
                    or set(record) != {"bytes", "sha256"}
                    or type(record["bytes"]) is not int
                    or not re.fullmatch(r"[0-9a-f]{64}", str(record["sha256"]))
                ):
                    raise ContractError(f"invalid pinned file record for {ref}")
            tables = entry.get("tables")
            if not isinstance(tables, list) or not tables or not set(tables) <= set(files):
                raise ContractError(f"audited source needs pinned tables: {ref}")
            if set(entry.get("protocol", {})) != {"allowed", "first_party", "verified", "checked"}:
                raise ContractError(f"audited source needs protocol evidence: {ref}")
    return registry


def source_path(root: Path, ref: str, version: int, name: str) -> Path:
    return root / ref / f"v{version}" / safe_filename(name)


def verify_files(registry: dict[str, Any], root: Path) -> None:
    for ref, entry in registry["sources"].items():
        for name, record in entry.get("files", {}).items():
            path = source_path(root, ref, entry["version"], name)
            if (
                path.is_symlink()
                or not path.is_file()
                or not path.resolve().is_relative_to(root.resolve())
                or path.stat().st_size != record["bytes"]
                or file_sha256(path) != record["sha256"]
            ):
                raise ContractError(f"extra source file disagrees with the lock: {ref}/{name}")


def replay_files(registry: dict[str, Any], root: Path, opener: Opener = urlopen) -> int:
    """Fetch any missing pinned file anonymously, then verify the complete lock."""
    fetched = 0
    for ref, entry in registry["sources"].items():
        for name, record in entry.get("files", {}).items():
            path = source_path(root, ref, entry["version"], name)
            if not path.exists():
                download(ref, entry["version"], name, path, record["bytes"], opener)
                fetched += 1
    verify_files(registry, root)
    return fetched


CATEGORY_RULES = (
    (
        "competition_copy",
        re.compile(r"train[ -]as[ -]test|competition (?:train|test) (?:data|copy)", re.I),
    ),
    (
        "model_or_weights",
        re.compile(r"\b(?:lora|adapter|weights?|checkpoint|gguf|wheels?|model)\b|encoder", re.I),
    ),
    (
        "features_or_oof",
        re.compile(
            r"feature|likelihood|\boof\b|embedding|logit|prior|readout|stylometr|tracker|snapshot",
            re.I,
        ),
    ),
    (
        "labeled_text",
        re.compile(r"passage|generation|corpus|pool|panel|texts?\b|rows\b|paragraph", re.I),
    ),
)
WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt", ".whl", ".onnx")
RELATED = re.compile(r"\bntl\b|name[ -]that[ -]llm|ntllm", re.I)


def categorize(meta: dict[str, Any]) -> str:
    """Heuristic class of a public dataset. The reviewed registry overrides it with a reason."""
    title = f"{meta.get('title') or ''} {meta.get('subtitle') or ''}"
    names = [str(f.get("name", "")) for f in meta.get("files", [])]
    if not RELATED.search(title):
        return "unrelated"
    if any(n.lower().endswith(WEIGHT_SUFFIXES) for n in names):
        return "model_or_weights"
    for category, pattern in CATEGORY_RULES:
        if pattern.search(title):
            return category
    return "unknown"


def candidate_records(
    registry: dict[str, Any], found: list[dict[str, Any]], metadata: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Every dataset met by the search or the registry, with the decision that applies to it."""
    refs = {item["ref"] for item in found} | set(registry["sources"])
    out = {}
    for ref in sorted(refs):
        meta = metadata.get(ref, {})
        entry = registry["sources"].get(ref)
        category = categorize(meta) if meta else "unknown"
        if entry:
            decision, reason = entry["decision"], entry["reason"]
        elif category == "labeled_text":
            decision, reason = "pending_review", "labeled_text_without_reviewed_adapter"
        else:
            decision, reason = "skip", category
        out[ref] = {
            "version": meta.get("currentVersionNumber"),
            "pinned_version": entry["version"] if entry else None,
            "license": meta.get("licenseName") or "",
            "license_allowed": bool(normalize_license(meta.get("licenseName") or "")),
            "last_updated": str(meta.get("lastUpdated") or "")[:10],
            "total_bytes": meta.get("totalBytes"),
            "category": category,
            "decision": decision,
            "reason": reason,
        }
    return out


def _frame(frame: pd.DataFrame, **columns: Any) -> pd.DataFrame:
    out = pd.DataFrame({name: columns.get(name, "") for name in NORMAL}, index=frame.index)
    for flag in ("flag_kb_proxy", "flag_kb_proxy_after_ruling"):
        out[flag] = pd.Series(columns.get(flag, False), index=frame.index).astype(bool)
    return out.astype({c: str for c in NORMAL if not c.startswith("flag_")}).reset_index(drop=True)


def _reasoning(setting: pd.Series) -> pd.Series:
    value = setting.astype(str).str.lower()
    return pd.Series(
        np.select(
            [
                value.str.contains(r'"effort":\s*"high"|effort=high|^high$', regex=True),
                value.str.contains(r'"enabled":\s*false|disabled|nothink|^off$|^none$', regex=True),
                value.str.contains(r'"effort":\s*"low"|effort=low|^low$', regex=True),
                value.str.contains(r"effort=minimal|^minimal$", regex=True),
            ],
            ["high", "off", "low", "minimal"],
            "default",
        ),
        index=setting.index,
    )


def _panel(frame: pd.DataFrame, ref: str, name: str) -> pd.DataFrame:
    return _frame(
        frame,
        text=frame.text,
        model=frame.model,
        source_dataset=ref,
        source_file=name,
        gen_route=frame.gen_route,
        gen_served_model=frame.gen_served_model,
        requested_model=frame.gen_requested_model,
        provider=frame.gen_served_provider,
        gen_date=frame.gen_date,
        gen_reasoning=_reasoning(frame.gen_reasoning),
        prompt_canon=frame.prompt_canon,
    )


def _matched(frame: pd.DataFrame, ref: str, name: str, official: bool = False) -> pd.DataFrame:
    route = np.where(frame.provider.str.contains("Google", case=False), "vertex", "openrouter")
    return _frame(
        frame,
        text=frame.text,
        model=frame.model,
        source_dataset=ref,
        source_file=name,
        gen_route=route,
        gen_served_model=frame.served_model,
        requested_model=frame.requested_model,
        provider=frame.provider,
        gen_date=frame.created,
        gen_reasoning=_reasoning(frame.reasoning_setting),
        prompt_canon="" if official else frame.prompt_id,
        official_prompt_id=frame.prompt_id if official else "",
    )


EXACT_LINEAGE = {
    "exact-gens-v3": "elliotthankinson/ntl-exact-gens-v3",
    "exact-gens-v3-or-paid": "elliotthankinson/ntl-exact-gens-v3",
    "tells-v4": "elliotthankinson/ntl-tells-v4",
}


def _exact(frame: pd.DataFrame, ref: str, name: str) -> pd.DataFrame:
    lineage = frame.source.map(EXACT_LINEAGE)
    if lineage.isna().any():
        raise ContractError(f"unknown exact-corpus lineage in {ref}")
    return _frame(
        frame,
        text=frame.text,
        model=frame.model,
        source_dataset=ref,
        source_file=name,
        prompt_group=frame.prompt_id.astype(str),
        lineage=lineage,
    )


REPACKAGED_LINEAGE = {
    "prvsiyan_direct_api": "prvsiyan/prvsiyans-extended-name-that-llm-dataset",
    "prvsiyan_instyle_pool_v1": "unknown/prvsiyan-instyle-pool-v1",
}


def _repackaged(frame: pd.DataFrame, ref: str, name: str) -> pd.DataFrame:
    if "source_dataset" in frame:
        origin = frame.source_dataset.astype(str)
    else:
        sub = frame.sub_source.astype(str)
        origin = sub.where(sub.str.fullmatch(HANDLE.pattern), frame.dataset_source.astype(str))
        origin = origin.map(lambda v: REPACKAGED_LINEAGE.get(v, v))
    group = frame.prompt_canon if "prompt_canon" in frame else frame.get("prompt_group", "")
    return _frame(
        frame,
        text=frame.text,
        model=frame.model,
        source_dataset=ref,
        source_file=name,
        prompt_canon=group,
        lineage=origin,
    )


def _prvsiyan(frame: pd.DataFrame, ref: str, name: str) -> pd.DataFrame:
    regen = frame.split.str.startswith("train_regen")
    vertex = frame.served_provider.str.contains("Vertex", case=False)
    proxy = frame.provider_route.eq("kaggle_proxy")
    date = frame.generated_at_utc.astype(str)
    return _frame(
        frame,
        text=frame.text,
        model=frame.model,
        source_dataset=ref,
        source_file=name,
        gen_route=np.where(vertex, "vertex", frame.provider_route),
        gen_served_model=frame.served_model_id,
        requested_model=frame.requested_model_id,
        provider=frame.served_provider,
        gen_date=date,
        gen_reasoning=_reasoning(frame.reasoning_setting),
        prompt_group=frame.prompt_id.astype(str),
        official_prompt_id=frame.source_prompt_id.where(regen, ""),
        split=frame.split,
        flag_kb_proxy=proxy,
        flag_kb_proxy_after_ruling=proxy & (date.str[:10] >= RULING_DATE),
    )


ADAPTERS: dict[str, Callable[..., pd.DataFrame]] = {
    "panel_completion": _panel,
    "matched_passages": _matched,
    "matched_passages_official_prompts": lambda f, r, n: _matched(f, r, n, official=True),
    "exact_corpus": _exact,
    "repackaged_pool": _repackaged,
    "prvsiyan_extended": _prvsiyan,
}


def adapt(adapter: str, frame: pd.DataFrame, ref: str, name: str) -> pd.DataFrame:
    if adapter not in ADAPTERS:
        raise ContractError("unknown source adapter")
    return ADAPTERS[adapter](frame.fillna(""), ref, name)


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, keep_default_na=False, dtype=str, low_memory=False)


def d0_reference(download_dir: Path, pool_rows: Path, config: dict[str, Any]) -> pd.DataFrame:
    """Status of every locked A1 input row: kept in D0, or the first rule that excluded it."""
    from .pool import POOL_COLUMNS, protocol_evidence
    from .sources import EXTRA

    protocols = pd.read_csv(download_dir / "source_protocol.csv", keep_default_na=False)
    evidence = {r["source_dataset"]: protocol_evidence(r) for r in protocols.to_dict("records")}
    metadata = json.loads((download_dir / "source_metadata.json").read_text())
    open_rows = pd.read_parquet(download_dir / "ntl_open_pool.parquet", columns=POOL_COLUMNS)
    extra = pd.read_csv(
        download_dir / "ntl_extra_passages_claude.csv",
        usecols=["text", "model", "prompt_id"],
        keep_default_na=False,
        dtype=str,
    ).rename(columns={"prompt_id": "prompt_group"})
    extra = extra.assign(
        source_dataset=EXTRA,
        source_file="ntl_extra_passages_claude.csv",
        gen_route="first_party_api",
    )
    records = []
    for frame in (open_rows.fillna(""), extra):
        for row in frame.itertuples(index=False):
            fields = row._asdict()
            ref = fields["source_dataset"]
            _, reason = classify_row(fields, metadata.get(ref, {}), evidence.get(ref, {}), config)
            text = fields["text"] if isinstance(fields["text"], str) else ""
            records.append((text_key(text), text, fields["model"], reason, ref))
    ref_rows = pd.DataFrame(records, columns=["key", "text", "label", "reason", "source"])
    pool = pd.read_parquet(pool_rows, columns=["row_key", "prompt_group"])
    groups = pool.drop_duplicates("row_key").set_index("row_key").prompt_group
    ref_rows = ref_rows.sort_values(["key", "reason", "source"], kind="stable")
    ref_rows = ref_rows.drop_duplicates("key").reset_index(drop=True)
    kept = ref_rows.key.isin(groups.index)
    ref_rows["status"] = np.where(kept, "kept", "excluded")
    ref_rows.loc[kept, "reason"] = ""
    ref_rows.loc[~kept & ref_rows.reason.eq(""), "reason"] = "F8_F9_F10_F12"
    ref_rows["prompt_group"] = ref_rows.key.map(groups).fillna("")
    return ref_rows


def _near_duplicates(
    rows: pd.DataFrame, candidates: np.ndarray, d0: pd.DataFrame, cut: float
) -> pd.Series:
    """Highest same-label char 3-5 gram cosine against every locked input row."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    best = pd.Series("", index=rows.index, dtype=object)
    for label in sorted(set(rows.loc[candidates, "label"])):
        query = [i for i in candidates if rows.at[i, "label"] == label]
        reference = d0.loc[d0.label.eq(label)].reset_index(drop=True)
        if reference.empty:
            continue
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), dtype=np.float32)
        vectorizer.fit(pd.concat([rows.loc[query, "text"], reference.text]))
        index = vectorizer.transform(reference.text).T.tocsr()
        for start in range(0, len(query), 256):
            part = query[start : start + 256]
            sims = vectorizer.transform(rows.loc[part, "text"]) @ index
            top = np.asarray(sims.argmax(axis=1)).ravel()
            score = sims.max(axis=1).toarray().ravel()
            for row, j, value in zip(part, top, score, strict=True):
                if value >= cut:
                    matched = reference.iloc[int(j)]
                    best[row] = (
                        "near_duplicate_d0"
                        if matched.status == "kept"
                        else "near_inherits_d0:" + matched.reason
                    )
    return best


def audit_rows(
    rows: pd.DataFrame,
    d0: pd.DataFrame,
    official: pd.DataFrame,
    sources: dict[str, dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Apply the audit rules in a fixed order. ``excluded_by`` names the first rule that fired."""
    rows = rows.reset_index(drop=True).copy()
    rows["label"] = rows.model
    rows["row_key"] = rows.text.map(text_key)
    rows["decision"] = rows.source_dataset.map(lambda ref: sources[ref]["decision"])
    rows["source_version"] = rows.source_dataset.map(lambda ref: sources[ref]["version"])
    rows["tier"] = ""
    rows["date_basis"] = ""
    rows["pool_prompt_group"] = ""
    rows["served_model_variant"] = False
    rows["excluded_by"] = ""

    def still() -> pd.Series:
        return rows.excluded_by.eq("")

    def mark(mask: pd.Series, reason: Any) -> None:
        target = mask & still()
        rows.loc[target, "excluded_by"] = (
            reason[target] if isinstance(reason, pd.Series) else reason
        )

    mark(rows.official_prompt_id.ne(""), "official_prompt_variant")
    reference = d0.set_index("key")
    status = rows.row_key.map(reference.status)
    mark(status.eq("kept"), "duplicate_d0")
    mark(status.eq("excluded"), "inherits_d0:" + rows.row_key.map(reference.reason).fillna(""))
    by_source = d0.groupby("source")
    excluded_lineage = {
        ref
        for ref, group in by_source
        if group.status.ne("kept").all() and group.reason.eq("F7").any()
    }
    lineage = rows.lineage.ne("")
    mark(lineage & rows.lineage.isin(excluded_lineage), "lineage_excluded")
    mark(lineage & rows.lineage.isin(set(sources)), "lineage_audited_original")
    mark(lineage, "lineage_unverified")
    mark(rows.flag_kb_proxy_after_ruling, "kb_proxy_after_ruling")
    allowed = config["filters"]["allowed_licenses"][0]
    for i in np.flatnonzero(still()):
        fields = rows.iloc[i].to_dict()
        ref = fields["source_dataset"]
        info = dict(metadata.get(ref, {}))
        if sources[ref]["decision"] == "quarantine":
            # Potential only: as if the pending license were approved. Never accepted.
            info["license"] = allowed
        result, reason = classify_row(fields, info, sources[ref]["protocol"], config)
        if reason:
            rows.at[i, "excluded_by"] = reason
        else:
            rows.at[i, "tier"] = result["tier"]
            rows.at[i, "date_basis"] = result["date_basis"]
            rows.at[i, "pool_prompt_group"] = result["prompt_group"]
            rows.at[i, "served_model_variant"] = result["served_model_variant"]
    vertex = rows.gen_route.str.contains("vertex", case=False)
    mark(rows.label.eq("gemini-3.7-flash") & ~vertex, "gemini37_route")
    near = _near_duplicates(
        rows, np.flatnonzero(still()), d0, config["filters"]["near_dup_char_cosine"]
    )
    mark(near.ne(""), near)
    open_rows = rows.loc[still()]
    conflict = open_rows.groupby("row_key").label.transform("nunique").gt(1)
    rows.loc[conflict.index[conflict], "excluded_by"] = "F8"
    ordered = rows.loc[still()].sort_values(
        ["row_key", "tier", "source_dataset", "source_file"], kind="stable"
    )
    rows.loc[ordered.index[ordered.duplicated("row_key")], "excluded_by"] = "duplicate_candidate"
    remaining = rows.loc[still()]
    if len(remaining):
        hits, _ = overlap_audit(
            remaining.reset_index(drop=True),
            official,
            config["filters"]["near_dup_char_cosine"],
            config["filters"]["prompt_centroid_cosine"],
        )
        rows.loc[remaining.index[hits], "excluded_by"] = "F9_F10"
    return rows


def _group_key(rows: pd.DataFrame) -> pd.Series:
    local = rows.source_dataset + "::" + rows.prompt_group
    return rows.prompt_canon.where(
        rows.prompt_canon.ne(""), local.where(rows.prompt_group.ne(""), "")
    )


def _window(date: str, cutoff: str) -> str:
    if not re.fullmatch(r"\d{4}-\d\d-\d\d.*", date):
        return "unknown"
    day = date[:10]
    if day < GEMINI_SWITCH_DATE:
        return "before_2026-10-08"
    return "before_cutoff" if day < cutoff else "after_cutoff"


def net_new_tables(
    rows: pd.DataFrame, d0: pd.DataFrame, official: pd.DataFrame, cutoff: str = "2026-11-01"
) -> dict[str, Any]:
    """Aggregate net-new evidence by class, source and tier. Contains no text and no ids."""
    accepted = rows.loc[rows.excluded_by.eq("") & rows.decision.eq("audit")]
    potential = rows.loc[rows.excluded_by.eq("") & rows.decision.eq("quarantine")]
    kept = d0.loc[d0.status.eq("kept") & d0.prompt_group.ne("")]
    d0_groups = set(kept.prompt_group)
    d0_cells = set(zip(kept.prompt_group, kept.label, strict=True))
    groups = _group_key(accepted)
    independent = {g for g in groups if g and g not in d0_groups}
    cells = {
        (g, label)
        for g, label in zip(groups, accepted.label, strict=True)
        if g in d0_groups and (g, label) not in d0_cells
    }
    per_group = kept.groupby("prompt_group").label.apply(list).to_dict()
    pairs = sum(sum(other != label for other in per_group[g]) for g, label in cells)
    table: dict[str, dict[str, dict[str, int]]] = {}
    for (label, ref, tier), n in (
        accepted.groupby(["label", "source_dataset", "tier"]).size().items()
    ):
        table.setdefault(label, {}).setdefault(ref, {})[tier] = int(n)
    by_class = {label: int(accepted.label.eq(label).sum()) for label in LABELS}
    gemini = rows.loc[rows.label.str.startswith("gemini-")]
    windows: dict[str, dict[str, int]] = {}
    for (window, outcome), n in (
        gemini.assign(
            window=gemini.gen_date.map(lambda d: _window(str(d), cutoff)),
            outcome=np.where(gemini.excluded_by.eq(""), "passed", "excluded"),
        )
        .groupby(["window", "outcome"])
        .size()
        .items()
    ):
        windows.setdefault(window, {})[outcome] = int(n)
    typography = {}
    for label in sorted(set(accepted.label)):
        texts = accepted.loc[accepted.label.eq(label), "text"]
        reference = official.loc[official.model.eq(label), "text"]
        typography[label] = {
            name: {
                "net_new": float(texts.str.contains(marker).mean()),
                "official": float(reference.str.contains(marker).mean())
                if len(reference)
                else None,
            }
            for name, marker in MARKERS.items()
        }
    zero = [label for label, n in by_class.items() if n == 0]
    return {
        "rows_by_class": by_class,
        "by_class_source_tier": table,
        "independent_prompts": len(independent),
        "cells_added_to_reference_prompts": len(cells),
        "cross_label_pairs_created": int(pairs),
        "quarantine_potential_by_class": {
            label: int(potential.label.eq(label).sum()) for label in LABELS
        },
        "rule_counts": {
            k: int(v)
            for k, v in rows.excluded_by.replace("", "passed_rules").value_counts().items()
        },
        "gemini_service_windows": windows,
        "typography_audit_only": typography,
        "gaps": {"zero_net_new_classes": len(zero), "classes": zero},
    }


def _counts(series: pd.Series, top: int = 40) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.value_counts().head(top).items()}


def source_records(
    rows: pd.DataFrame, registry: dict[str, Any], metadata: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Per-source provenance for every audited or quarantined source."""
    out = {}
    for ref, entry in registry["sources"].items():
        if entry["decision"] not in ("audit", "quarantine"):
            continue
        part = rows.loc[rows.source_dataset.eq(ref)]
        passed = part.loc[part.excluded_by.eq("")]
        dates = part.gen_date.astype(str).str[:10]
        dated = dates.str.fullmatch(r"\d{4}-\d\d-\d\d")
        info = metadata.get(ref, {})
        pairs = part.requested_model.where(part.requested_model.ne(""), "<unrecorded>")
        pairs = (
            pairs
            + " -> "
            + part.gen_served_model.where(part.gen_served_model.ne(""), "<unrecorded>")
        )
        out[ref] = {
            "version": entry["version"],
            "decision": entry["decision"],
            "reason": entry["reason"],
            "license": info.get("raw_license", ""),
            "license_allowed": info.get("license", "") != "",
            "public": bool(info.get("public", False)),
            "attribution": f"https://www.kaggle.com/datasets/{ref}/versions/{entry['version']}",
            "files": entry["files"],
            "lineage": entry.get("lineage", []),
            "prompt_source": entry.get("prompt_source", ""),
            "rows": int(len(part)),
            "passed_rules": int(len(passed)),
            "accepted_rows": int(len(passed)) if entry["decision"] == "audit" else 0,
            "requested_to_served": _counts(pairs),
            "providers": _counts(part.provider.replace("", "<unrecorded>")),
            "routes": _counts(part.gen_route.replace("", "<unrecorded>")),
            "generation_dates": {
                "min": dates[dated].min() if dated.any() else None,
                "max": dates[dated].max() if dated.any() else None,
                "row_dated_fraction": float(dated.mean()) if len(part) else 0.0,
            },
            "tiers_passed": _counts(passed.tier),
            "rule_counts": _counts(part.excluded_by.replace("", "passed_rules")),
            "kb_proxy_passed": int(passed.flag_kb_proxy.sum()),
            "kb_proxy_after_ruling_passed": int(passed.flag_kb_proxy_after_ruling.sum()),
        }
    return out


def live_metadata(refs: list[str], request: Callable[[str], dict] | None = None) -> dict:
    from .sources import public_metadata

    out = {}
    for ref in refs:
        try:
            out[ref] = public_metadata(ref) if request is None else public_metadata(ref, request)
        except (OSError, ValueError) as exc:
            out[ref] = {
                "public": False,
                "license": "",
                "version": None,
                "error": type(exc).__name__,
            }
    return out


def load_sources(registry: dict[str, Any], root: Path) -> pd.DataFrame:
    frames = []
    for ref, entry in registry["sources"].items():
        if entry["decision"] not in ("audit", "quarantine"):
            continue
        for name in entry["tables"]:
            table = read_table(source_path(root, ref, entry["version"], name))
            frames.append(adapt(entry["adapter"], table, ref, name))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=NORMAL)


def public_projection(
    candidates: dict[str, Any], accepted: dict[str, Any], tables: dict[str, Any]
) -> dict[str, Any]:
    """The aggregate files that may enter Git. Typography keeps net-new rates only."""
    typography = {
        label: {name: rates["net_new"] for name, rates in values.items()}
        for label, values in tables["typography_audit_only"].items()
    }
    return {
        "candidates.json": candidates,
        "accepted.json": accepted,
        "net_new.json": {**tables, "typography_audit_only": typography},
    }


def view_metadata(refs: list[str], opener: Opener = urlopen) -> dict[str, dict[str, Any]]:
    """Anonymous dataset cards: title, license, version and file names (no descriptions kept)."""
    out = {}
    for ref in refs:
        try:
            card = fetch_json(f"{API}/datasets/view/{ref}", opener)
        except (OSError, ValueError) as exc:
            out[ref] = {"error": type(exc).__name__}
            continue
        out[ref] = {
            key: card.get(key)
            for key in (
                "title",
                "subtitle",
                "licenseName",
                "lastUpdated",
                "totalBytes",
                "currentVersionNumber",
                "isPrivate",
            )
        } | {"files": [{"name": f.get("name", "")} for f in card.get("files", [])]}
    return out


def run_audit(
    registry_path: Path,
    data_root: Path,
    d0_download: Path,
    d0_pool_rows: Path,
    official_csv: Path,
    out: Path,
    config: dict[str, Any],
    *,
    search: bool = True,
    opener: Opener = urlopen,
) -> dict[str, Any]:
    """Replay the lock, audit every pinned table and write private outputs plus a projection."""
    registry = validate_registry(json.loads(registry_path.read_text(encoding="utf-8")))
    out.mkdir(parents=True, exist_ok=False)
    fetched = replay_files(registry, data_root, opener)
    found = (
        search_datasets(registry["search"]["queries"], registry["search"]["pages"], opener)
        if search
        else []
    )
    refs = sorted(set(registry["sources"]) | {item["ref"] for item in found})
    cards = {item["ref"]: dict(item) for item in found}
    cards.update(view_metadata(sorted(registry["sources"]), opener))
    audited = {
        ref: entry
        for ref, entry in registry["sources"].items()
        if entry["decision"] in ("audit", "quarantine")
    }
    metadata = {}
    for ref, entry in audited.items():
        card = cards.get(ref, {})
        raw = card.get("licenseName") or ""
        metadata[ref] = {
            "public": card.get("isPrivate") is False,
            "license": normalize_license(raw),
            "raw_license": raw,
            "version": entry["version"],
            "live_version": card.get("currentVersionNumber"),
            "last_updated": str(card.get("lastUpdated") or "")[:10],
        }
    rows = load_sources(registry, data_root)
    d0 = d0_reference(d0_download, d0_pool_rows, config)
    official = pd.read_csv(
        official_csv, keep_default_na=False, usecols=["text", "prompt_id", "model"], dtype=str
    )
    result = audit_rows(rows, d0, official, audited, metadata, config)
    tables = net_new_tables(result, d0, official, config["filters"]["gemini_drift_cutoff"])
    records = source_records(result, registry, metadata)
    candidates = candidate_records(registry, found, cards)
    for ref, record in records.items():
        candidates[ref]["provenance"] = record
    accepted = {}
    for ref, record in records.items():
        part = result.loc[result.source_dataset.eq(ref) & result.excluded_by.eq("")]
        if record["accepted_rows"]:
            accepted[ref] = record | {
                "accepted_by_class": _counts(part.label, len(LABELS)),
                "accepted_by_tier": _counts(part.tier),
            }
    from ntl_baseline.artifacts import write_json_new, write_parquet_new

    projection = public_projection(candidates, accepted, tables)
    for name, value in projection.items():
        write_json_new(out / name, value)
    write_json_new(out / "source_metadata_live.json", metadata)
    write_json_new(
        out / "run.json",
        {
            "registry_sha256": file_sha256(registry_path),
            "fetched_files": fetched,
            "searched": search,
            "candidates": len(refs),
            "audited_rows": int(len(result)),
            "d0_reference_rows": int(len(d0)),
        },
    )
    write_parquet_new(out / "audit_rows.parquet", result)
    write_parquet_new(
        out / "net_new_rows.parquet",
        result.loc[result.excluded_by.eq("") & result.decision.eq("audit")].reset_index(drop=True),
    )
    return projection
