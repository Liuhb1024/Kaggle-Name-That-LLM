"""Synthetic checks for the extra public-source audit. No competition passages."""

import hashlib
import io
import json

import pandas as pd
import pytest

from ntl_baseline.constants import ContractError
from ntl_member import extra_sources as ex

CONFIG = {
    "seed": 0,
    "filters": {
        "min_words": 3,
        "max_words": 40,
        "gemini_drift_cutoff": "2026-11-01",
        "kimi_reasoning": ["high"],
        "near_dup_char_cosine": 0.8,
        "prompt_centroid_cosine": 0.5,
        "allowed_licenses": ["CC BY 4.0", "CC0 1.0"],
    },
}


class Response(io.BytesIO):
    def __init__(self, payload, url):
        super().__init__(payload)
        self.url = url

    def geturl(self):
        return self.url


def opener_for(payload, final="https://storage.googleapis.com/kagglesdsdata/datasets/1/2/f.csv"):
    seen = []

    def opener(request, timeout):
        seen.append(request)
        return Response(payload, final)

    return opener, seen


def test_anonymous_download_pins_size_and_host(tmp_path):
    payload = b"a,b\n1,2\n"
    opener, seen = opener_for(payload)
    record = ex.download("owner/data", 3, "f.csv", tmp_path / "f.csv", len(payload), opener)
    assert record == {
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "storage_path": "/kagglesdsdata/datasets/1/2",
    }
    request = seen[0]
    assert "datasetVersionNumber=3" in request.full_url
    assert request.get_header("Authorization") is None
    assert "NTL public-source audit" in request.get_header("User-agent")
    with pytest.raises(FileExistsError):
        ex.download("owner/data", 3, "f.csv", tmp_path / "f.csv", len(payload), opener)
    for kwargs in (
        {"expected": len(payload) + 1},
        {"final": "http://storage.googleapis.com/x"},
        {"final": "https://attacker.example/x"},
    ):
        bad, _ = opener_for(payload, kwargs.get("final", "https://www.kaggle.com/x"))
        target = tmp_path / f"bad-{len(list(tmp_path.iterdir()))}.csv"
        with pytest.raises(ContractError):
            ex.download("owner/data", 3, "f.csv", target, kwargs.get("expected", 8), bad)
        assert not target.exists() and not target.with_suffix(".partial").exists()
    with pytest.raises(ContractError):
        ex.download("../escape", 3, "f.csv", tmp_path / "x", 8, opener)


def registry(tmp_path, payload=b"x"):
    path = tmp_path / "root/owner/data/v2/rows.csv"
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    return {
        "format": ex.REGISTRY_FORMAT,
        "audited_on": "2026-11-29",
        "search": {"queries": ["ntl"], "pages": 1},
        "sources": {
            "owner/data": {
                "version": 2,
                "decision": "audit",
                "reason": "candidate_text",
                "adapter": "panel_completion",
                "files": {
                    "rows.csv": {
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                },
                "tables": ["rows.csv"],
                "lineage": [],
                "prompt_source": "fixture",
                "protocol": {
                    "allowed": True,
                    "first_party": False,
                    "verified": True,
                    "checked": True,
                },
                "official_prompt_ids": False,
            },
            "other/weights": {"version": 1, "decision": "not_text", "reason": "model_weights"},
        },
    }


def test_registry_lock_replay_rejects_changes(tmp_path):
    reg = ex.validate_registry(registry(tmp_path))
    ex.verify_files(reg, tmp_path / "root")
    (tmp_path / "root/owner/data/v2/rows.csv").write_bytes(b"y")
    with pytest.raises(ContractError, match="lock"):
        ex.verify_files(reg, tmp_path / "root")
    broken = registry(tmp_path / "again")
    broken["sources"]["owner/data"]["decision"] = "maybe"
    with pytest.raises(ContractError):
        ex.validate_registry(broken)
    broken = registry(tmp_path / "third")
    broken["sources"]["owner/data"]["files"] = {"../x.csv": {"bytes": 1, "sha256": "0" * 64}}
    with pytest.raises(ContractError):
        ex.validate_registry(broken)


def test_categories_from_public_metadata():
    def meta(title, *names):
        return {"title": title, "subtitle": "", "files": [{"name": n} for n in names]}

    assert ex.categorize(meta("NTL LoRA adapters", "a.safetensors")) == "model_or_weights"
    assert ex.categorize(meta("NTL train as test", "test.csv")) == "competition_copy"
    assert ex.categorize(meta("NTL likelihood features of train", "f.csv")) == "features_or_oof"
    assert ex.categorize(meta("Name That LLM passages", "p.csv")) == "labeled_text"
    assert ex.categorize(meta("Russian grocery prices", "p.csv")) == "unrelated"


def test_prvsiyan_adapter_maps_reasoning_proxy_flags_and_official_variants():
    frame = pd.DataFrame(
        {
            "text": ["one two three four"] * 4,
            "model": ["kimi-k3", "kimi-k3", "gpt-5.5", "gemini-3.7-flash"],
            "requested_model_id": ["moonshotai/kimi-k3"] * 2 + ["gpt-5.5-2026-04-23", "x"],
            "served_model_id": ["moonshotai/kimi-k3"] * 2 + ["gpt-5.5-2026-04-23", "x"],
            "served_provider": ["Moonshot AI", "Alibaba", "Kaggle Model Proxy", "Google AI Studio"],
            "provider_route": ["openrouter", "openrouter", "kaggle_proxy", "openrouter"],
            "generated_at_utc": [
                "2026-10-17T01:00:00Z",
                "2026-10-17T01:00:00Z",
                "2026-10-29T00:00:00Z",
                "2026-10-17T00:00:00Z",
            ],
            "reasoning_setting": [
                'sent {"reasoning": {"effort": "high"}}',
                'sent {"reasoning": {"enabled": false}}',
                "default",
                "default",
            ],
            "split": ["new", "new_kimi_nothink", "new2", "train_regen"],
            "prompt_id": ["n1", "n1", "m1", "t1"],
            "source_prompt_id": ["", "", "", "abcd"],
        }
    )
    rows = ex.adapt("prvsiyan_extended", frame, "prvsiyan/ext", "passages.csv")
    assert rows.gen_reasoning.tolist() == ["high", "off", "default", "default"]
    assert rows.flag_kb_proxy.tolist() == [False, False, True, False]
    assert rows.flag_kb_proxy_after_ruling.tolist() == [False, False, True, False]
    assert rows.official_prompt_id.tolist() == ["", "", "", "abcd"]
    assert rows.prompt_group.tolist() == ["n1", "n1", "m1", "t1"]


def world(tmp_path):
    """A locked reference with kept and excluded rows, and one candidate source."""
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split()

    def sentence(i, n=8):
        return " ".join(f"{words[(i + j) % len(words)]}{i}" for j in range(n))

    d0 = pd.DataFrame(
        {
            "key": [ex.text_key(sentence(i)) for i in range(4)],
            "text": [sentence(i) for i in range(4)],
            "label": ["gpt-5.5", "gpt-5.5", "claude-opus-5", "gemini-3.8-flash"],
            "status": ["kept", "excluded", "kept", "kept"],
            "reason": ["", "F7", "", ""],
            "source": ["a/x", "b/rewrite", "a/x", "a/x"],
            "prompt_group": ["p1", "p1", "p1", "p2"],
        }
    )
    candidate = pd.DataFrame(
        {
            "text": [
                sentence(0),  # duplicate of kept reference row
                sentence(1).upper(),  # alias of an excluded reference row
                sentence(2) + " extra",  # near copy of a kept row
                sentence(20),  # official prompt variant
                sentence(21),  # gemini-3.7 outside documented Vertex route
                sentence(22),  # gemini after the drift cutoff
                sentence(23),  # conflicting label across candidate rows
                sentence(23),
                sentence(24),  # accepted net-new row in an existing reference prompt
                sentence(25),  # accepted net-new row with an independent prompt
            ],
            "model": [
                "gpt-5.5",
                "gpt-5.5",
                "claude-opus-5",
                "gpt-5.5",
                "gemini-3.7-flash",
                "gemini-3.6-flash",
                "gpt-5.5",
                "gpt-6-astra",
                "claude-fable-5",
                "kimi-k3",
            ],
            "source_dataset": "owner/data",
            "source_file": "rows.csv",
            "gen_route": ["openrouter"] * 4 + ["ai_studio"] + ["vertex"] + ["openrouter"] * 4,
            "gen_served_model": [
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "claude-fable-5",
                "moonshotai/kimi-k3",
            ],
            "requested_model": "",
            "provider": "",
            "gen_date": ["2026-10-17"] * 5 + ["2026-11-05"] + ["2026-10-17"] * 4,
            "gen_reasoning": [""] * 9 + ["high"],
            "prompt_canon": ["", "", "", "", "", "", "", "", "p1", "q9"],
            "prompt_group": "",
            "official_prompt_id": ["", "", "", "abcd", "", "", "", "", "", ""],
            "lineage": "",
            "split": "",
            "flag_kb_proxy": False,
            "flag_kb_proxy_after_ruling": False,
        }
    )
    official = pd.DataFrame(
        {
            "text": ["unrelated official words here"] * 2,
            "prompt_id": ["abcd", "abcd"],
            "model": ["gpt-5.5", "claude-opus-5"],
        }
    )
    return d0, candidate, official


def test_audit_inherits_lineage_dedups_aliases_and_counts_net_new(tmp_path):
    d0, candidate, official = world(tmp_path)
    source = {
        "decision": "audit",
        "version": 2,
        "protocol": {"allowed": True, "first_party": False, "verified": True, "checked": True},
    }
    info = {"public": True, "license": "CC0 1.0", "version": 2, "last_updated": "2026-11-24"}
    rows = ex.audit_rows(
        candidate, d0, official, {"owner/data": source}, {"owner/data": info}, CONFIG
    )
    assert rows.excluded_by.tolist() == [
        "duplicate_d0",
        "inherits_d0:F7",
        "near_duplicate_d0",
        "official_prompt_variant",
        "gemini37_route",
        "F5",
        "F8",
        "F8",
        "",
        "",
    ]
    tables = ex.net_new_tables(rows, d0, official)
    assert tables["rows_by_class"]["claude-fable-5"] == 1
    assert tables["rows_by_class"]["kimi-k3"] == 1
    assert tables["independent_prompts"] == 1
    assert tables["cells_added_to_reference_prompts"] == 1
    assert tables["by_class_source_tier"]["claude-fable-5"]["owner/data"] == {"A": 1}
    assert tables["gaps"]["zero_net_new_classes"] == 16


def test_quarantined_sources_are_counted_but_never_accepted(tmp_path):
    d0, candidate, official = world(tmp_path)
    source = {
        "decision": "quarantine",
        "version": 2,
        "protocol": {"allowed": True, "first_party": False, "verified": True, "checked": True},
    }
    # The license of a quarantined source is pending, so potential is counted as if approved.
    info = {"public": True, "license": "", "version": 2, "last_updated": "2026-11-24"}
    rows = ex.audit_rows(
        candidate, d0, official, {"owner/data": source}, {"owner/data": info}, CONFIG
    )
    assert set(rows.loc[rows.excluded_by == "", "decision"]) == {"quarantine"}
    tables = ex.net_new_tables(rows, d0, official)
    assert sum(tables["rows_by_class"].values()) == 0
    assert tables["quarantine_potential_by_class"]["kimi-k3"] == 1


def test_public_projection_has_no_text_ids_or_paths(tmp_path):
    d0, candidate, official = world(tmp_path)
    source = {
        "decision": "audit",
        "version": 2,
        "protocol": {"allowed": True, "first_party": False, "verified": True, "checked": True},
    }
    info = {"public": True, "license": "CC0 1.0", "version": 2, "last_updated": "2026-11-24"}
    rows = ex.audit_rows(
        candidate, d0, official, {"owner/data": source}, {"owner/data": info}, CONFIG
    )
    payload = json.dumps(ex.net_new_tables(rows, d0, official))
    for forbidden in ("alpha", "abcd", "/tmp", str(tmp_path)):
        assert forbidden not in payload


def test_new_sources_drop_proxy_rows_generated_after_the_ruling(tmp_path):
    d0, candidate, official = world(tmp_path)
    candidate.loc[9, ["flag_kb_proxy", "flag_kb_proxy_after_ruling"]] = True
    source = {
        "decision": "audit",
        "version": 2,
        "protocol": {"allowed": True, "first_party": False, "verified": True, "checked": True},
    }
    info = {"public": True, "license": "CC0 1.0", "version": 2, "last_updated": "2026-11-24"}
    rows = ex.audit_rows(
        candidate, d0, official, {"owner/data": source}, {"owner/data": info}, CONFIG
    )
    assert rows.excluded_by.iloc[9] == "kb_proxy_after_ruling"
