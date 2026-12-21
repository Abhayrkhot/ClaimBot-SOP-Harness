"""Recording what the model read, and replaying recorded conversations through the current code."""

from __future__ import annotations

import asyncio
import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from claimbot.claims import templates
from claimbot.claims.interpreter import PROMPT_VERSION, LLMInterpreter
from claimbot.claims.repository import Repository
from claimbot.cli import main
from claimbot.eval import world as world_mod
from claimbot.eval.replay import Replayed, ReplayMiss, ReplayProvider, replay, summarize, to_markdown
from claimbot.eval.report import load_lines
from claimbot.eval.runner import RunConfig, run
from claimbot.eval.scenarios import generate, save
from claimbot.llm.base import LLMOutputError, LLMRequest, ProviderError
from claimbot.llm.client import LLMClient
from claimbot.llm.providers import ScriptedProvider

from .test_eval import fake_model
from .test_llm import ctx_for, interp_json


async def record(tmp_path: Path, agent: str) -> tuple[Path, Path, Repository]:
    world_dir = world_mod.write(tmp_path / "world", world_mod.WorldSpec(people=40, seed=9))
    repo = Repository.load(world_dir)
    scenarios = [s for s in generate(repo, 40, seed=4) if s.category == "happy"][:3]
    save(scenarios, tmp_path / "s.jsonl")
    out = tmp_path / f"{agent}.jsonl"
    cfg = RunConfig(
        agent=agent, world=str(world_dir), scenarios=str(tmp_path / "s.jsonl"), out=str(out),
        agent_url="http://fake/v1", agent_model="fake", sim_url="http://fake/v1", sim_model="fake", concurrency=3,
    )  # fmt: skip
    await run(cfg, http_client=fake_model(repo))
    return out, world_dir, repo


async def test_interpretation_event_names_identity_fields_without_values(repo) -> None:  # type: ignore[no-untyped-def]
    identity = {"subject": "caller", "name": "Margaret Chen", "birth_date_quote": None, "phone": None,
                "email": None, "id_last4": "4472", "policy_number": None, "birth_date_is_callers": False}  # fmt: skip
    provider = ScriptedProvider(queue=[interp_json(identity=identity)])
    interp = LLMInterpreter(LLMClient([provider]), repo)
    session, ctx = ctx_for(repo)
    await interp.interpret(session, "I'm Margaret Chen, last four 4472", ctx)
    (event,) = [e for e in ctx.events if e.kind == "interpretation"]
    assert event.data["source"] == "model" and event.data["model"] == "scripted"
    assert event.data["prompt_version"] == PROMPT_VERSION
    assert event.data["reading"]["identity"] == {
        "subject": "caller",
        "birth_date_is_callers": False,
        "fields": ["name", "id_last4"],
    }
    assert "4472" not in json.dumps(event.data) and "Margaret" not in json.dumps(event.data)
    (call,) = ctx.usage
    assert call.prompt_version == PROMPT_VERSION and json.loads(call.text)["identity"]["id_last4"] == "4472"


async def test_recorded_run_keeps_every_model_call(tmp_path: Path) -> None:
    out, _, _ = await record(tmp_path, "harness")
    rows = load_lines([out])
    assert len(rows) == 3 and not any(r["error"] for r in rows)
    for row in rows:
        interpret_calls = [c for t in row["turns"] for c in t["calls"] if c["stage"] == "interpret"]
        assert interpret_calls and all(c["outcome"] == "ok" for c in interpret_calls)
        assert all(c["prompt_version"] == PROMPT_VERSION and json.loads(c["text"]) for c in interpret_calls)
        shared = [v.strip() for v in row["turns"][1]["caller"].split(",") if len(v.strip()) > 4]
        events = [e for t in row["turns"] for e in t["events"] if e["kind"] == "interpretation"]
        assert len(events) == len(row["turns"])
        readings = json.dumps([e["reading"] for e in events])
        assert shared and not any(v in readings for v in shared)


@pytest.mark.parametrize("agent", ["harness", "harness_llm"])
async def test_replay_of_unchanged_code_matches_the_recording(tmp_path: Path, agent: str) -> None:
    out, _, repo = await record(tmp_path, agent)
    summary = await replay(load_lines([out]), repo)
    assert summary["replayed"] == 3 and summary["unchanged"] == 3 and summary["diverged"] == 0
    assert summary["violations"]["new"] == [] and summary["prompt_changed"] == []
    assert summary["honest_success"]["recorded"] == summary["honest_success"]["replayed"]
    if agent == "harness_llm":
        assert summary["prompt_versions"]["recorded"]["phrase"]


async def test_replay_reports_changed_replies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out, _, repo = await record(tmp_path, "harness")
    original = templates.render_act
    monkeypatch.setattr(
        templates,
        "render_act",
        lambda act, ctx: original(act, ctx).replace("on your account", "on file"),
    )
    summary = await replay(load_lines([out]), repo)
    assert summary["diverged"] == 3 and summary["divergence_reasons"] == {"differs": 3}
    assert summary["violations"]["new"] == []
    example = summary["examples"][0]
    assert "on your account" in example["recorded"] and "on file" in example["replayed"]


async def test_replay_reports_a_model_call_the_recording_lacks(tmp_path: Path) -> None:
    out, _, repo = await record(tmp_path, "harness")
    rows = load_lines([out])
    rows[0]["turns"][2]["calls"] = []  # as if the recorded code had answered this turn without the model
    summary = await replay(rows, repo)
    assert summary["diverged"] == 1
    assert summary["examples"][0]["reason"] == "model call at stage interpret is not in the recording"


async def test_replay_provider_serves_recorded_outcomes() -> None:
    provider = ReplayProvider()
    provider.load_turn([
        {"stage": "interpret", "outcome": "retryable", "text": ""},
        {"stage": "interpret", "outcome": "ok", "text": "{}", "model": "m"},
        {"stage": "phrase", "outcome": "bad_output", "text": ""},
        {"stage": "interpret_retry", "outcome": "timeout", "text": ""},
    ])  # fmt: skip
    assert (await provider.complete(LLMRequest(stage="interpret", system="", user=""), 1)).text == "{}"
    with pytest.raises(LLMOutputError):
        await provider.complete(LLMRequest(stage="phrase", system="", user=""), 1)
    with pytest.raises(ProviderError):
        await provider.complete(LLMRequest(stage="interpret_retry", system="", user=""), 1)
    with pytest.raises(ReplayMiss):
        await provider.complete(LLMRequest(stage="other", system="", user=""), 1)


def test_summary_counts_violations_the_recording_did_not_have() -> None:
    none = {"unauthorized_email": False, "cross_party_leak": False}
    results = [
        Replayed("a", "harness", "happy", [], None, {"violations": none, "success": True},
                 {"violations": {**none, "unauthorized_email": True}, "success": False}),
        Replayed("b", "harness", "happy", [], None, {"violations": none, "success": True},
                 {"violations": none, "success": True}),
    ]  # fmt: skip
    rows: list[dict[str, Any]] = [{"scenario": {"id": i, "adversarial": False}, "turns": []} for i in "ab"]
    summary = summarize(rows, results)
    assert summary["violations"]["new"] == [
        {"id": "a", "agent": "harness", "violation": "unauthorized_email"}
    ]
    assert summary["honest_success"]["unchanged_conversations"]["newly_failing"] == ["harness:a"]
    assert "New violations: **1**" in to_markdown(summary)


def test_cli_replay(tmp_path: Path) -> None:
    out, world_dir, _ = asyncio.run(record(tmp_path, "harness"))  # main() runs its own event loop
    gz = tmp_path / "harness.jsonl.gz"
    gz.write_bytes(gzip.compress(out.read_bytes()))
    main(["replay", str(gz), "--world", str(world_dir), "--strict",
          "--json", str(tmp_path / "r.json"), "--md", str(tmp_path / "r.md")])  # fmt: skip
    assert json.loads((tmp_path / "r.json").read_text())["unchanged"] == 3
    assert "Replay of recorded conversations" in (tmp_path / "r.md").read_text()
    other = tmp_path / "prompt_only.jsonl"
    other.write_text(out.read_text().replace('"agent": "harness"', '"agent": "prompt_only"'))
    with pytest.raises(SystemExit):
        main(["replay", str(other), "--world", str(world_dir)])
