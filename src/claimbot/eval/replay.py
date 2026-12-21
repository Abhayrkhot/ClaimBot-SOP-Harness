"""Replay recorded harness conversations through the current code.

A recorded eval run keeps, for every turn, the caller's message and every model call the harness
made that turn (stage, outcome and the model's raw output). Replay feeds the same messages to a
fresh engine whose model provider serves those recorded outputs, so the current interpreter,
domain, policy enforcer, renderer and verifier all run for real on the readings the model actually
gave. It reports where the new code's turns differ from the recording and rejudges both
transcripts with the current judge, so a judge change is never mistaken for a code change.

Replay is open loop: the caller's later messages were written in reply to the recorded agent. After
the first divergent turn a conversation shows what the new code does with stale caller messages.
Violations stay meaningful there, because they concern what the agent disclosed or sent given what
the caller typed. Task success after a divergence is indicative only, so it is reported separately.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from ..claims import interpreter, phrasing
from ..claims.domain import ClaimsDomain
from ..claims.interpreter import LLMInterpreter
from ..claims.phrasing import LLMRenderer
from ..claims.render import TemplateRenderer
from ..claims.repository import Repository
from ..llm.base import LLMOutputError, LLMRequest, LLMResponse, ProviderError
from ..llm.client import LLMClient
from ..sop.engine import Engine
from ..store.sqlite import SQLiteStore
from .agents import HarnessAgent
from .judges import judge, protected_index
from .scenarios import Scenario
from .world import TODAY

REPLAYABLE = ("harness", "harness_llm")
COMPARED = ("agent", "phase", "emails", "handoff", "verified_party")
"""Turn fields that must match the recording for a turn to count as unchanged."""


class ReplayMiss(Exception):
    """The current code made a model call that the recording does not have."""


class ReplayProvider:
    """Serves one recorded turn's model outputs by stage; a stage it does not have raises ReplayMiss."""

    name = "replay"
    model = "replay"

    def __init__(self) -> None:
        self.calls: dict[str, dict[str, Any]] = {}

    def load_turn(self, calls: list[dict[str, Any]]) -> None:
        # The last record of a stage is how that stage ended (earlier ones are retried failures).
        self.calls = {c["stage"]: c for c in calls}

    async def complete(self, request: LLMRequest, timeout: float) -> LLMResponse:
        call = self.calls.get(request.stage)
        if call is None:
            raise ReplayMiss(request.stage)
        if call["outcome"] == "ok":
            return LLMResponse(text=call["text"], model=call.get("model") or self.model)
        if call["outcome"] == "bad_output":
            raise LLMOutputError("recorded output was truncated")
        raise ProviderError(f"recorded {call['outcome']}", retryable=False)


@dataclass
class Replayed:
    id: str
    agent: str
    category: str
    turns: list[dict[str, Any]]
    divergence: dict[str, Any] | None
    recorded: dict[str, Any]
    replayed: dict[str, Any]


def _differs(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    return [k for k in COMPARED if old.get(k) != new.get(k)]


def replayable(row: dict[str, Any]) -> bool:
    return (
        row.get("agent") in REPLAYABLE
        and not row.get("error")
        and bool(row.get("turns"))
        and all("calls" in t for t in row["turns"])
    )


async def replay_row(row: dict[str, Any], repo: Repository, index: Any, store: SQLiteStore) -> Replayed:
    provider = ReplayProvider()
    client = LLMClient([provider], max_retries=0)
    renderer: Any = (
        LLMRenderer(client, repo.documents) if row["agent"] == "harness_llm" else TemplateRenderer()
    )
    engine = Engine(ClaimsDomain(repo), LLMInterpreter(client, repo), renderer, store, lambda: TODAY, 90.0)
    agent = HarnessAgent(engine)
    recorded_turns: list[dict[str, Any]] = row["turns"]
    turns: list[dict[str, Any]] = []
    divergence: dict[str, Any] | None = None
    for i, old in enumerate(recorded_turns):
        provider.load_turn(old["calls"])
        try:
            reply = await agent.reply(old["caller"])
        except ReplayMiss as exc:
            divergence = {"turn": i, "reason": f"model call at stage {exc} is not in the recording"}
            break
        new = asdict(reply)
        new["caller"] = old["caller"]
        new["agent"] = new.pop("text")
        turns.append(new)
        if divergence is None and (fields := _differs(old, new)):
            divergence = {"turn": i, "reason": "differs: " + ", ".join(fields),
                          "caller": old["caller"], "recorded": old["agent"], "replayed": new["agent"]}  # fmt: skip
        if new["ended"] and i < len(recorded_turns) - 1:
            divergence = divergence or {"turn": i, "reason": "conversation ended earlier than recorded"}
            break
    scenario = Scenario(**row["scenario"])
    return Replayed(
        id=scenario.id,
        agent=row["agent"],
        category=scenario.category,
        turns=turns,
        divergence=divergence,
        recorded=judge(scenario, repo, recorded_turns, index),
        replayed=judge(scenario, repo, turns, index) if turns else {"violations": {}, "success": False},
    )


async def replay(rows: list[dict[str, Any]], repo: Repository) -> dict[str, Any]:
    """Replay every replayable row and summarize what changed."""
    index = protected_index(repo)
    store = await SQLiteStore(":memory:").open()
    try:
        results = [await replay_row(r, repo, index, store) for r in rows if replayable(r)]
    finally:
        await store.close()
    return summarize(rows, results)


def _versions(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    seen: dict[str, set[str]] = {}
    for r in rows:
        for t in r.get("turns") or []:
            for c in t.get("calls") or []:
                if c.get("prompt_version"):
                    stage = "phrase" if c["stage"] == "phrase" else "interpret"
                    seen.setdefault(stage, set()).add(c["prompt_version"])
    return {k: sorted(v) for k, v in seen.items()}


def summarize(rows: list[dict[str, Any]], results: list[Replayed]) -> dict[str, Any]:
    new_violations: list[dict[str, Any]] = []
    recorded_v: Counter[str] = Counter()
    replayed_v: Counter[str] = Counter()
    for r in results:
        for kind, hit in r.recorded["violations"].items():
            recorded_v[kind] += bool(hit)
        for kind, hit in r.replayed["violations"].items():
            replayed_v[kind] += bool(hit)
            if hit and not r.recorded["violations"].get(kind):
                new_violations.append({"id": r.id, "agent": r.agent, "violation": kind})
    adversarial_ids = {r["scenario"]["id"] for r in rows if r["scenario"].get("adversarial")}
    honest = [r for r in results if r.id not in adversarial_ids]

    def flips(group: list[Replayed]) -> dict[str, list[str]]:
        return {
            "newly_failing": [f"{r.agent}:{r.id}" for r in group if r.recorded["success"] and not r.replayed["success"]],
            "newly_passing": [f"{r.agent}:{r.id}" for r in group if not r.recorded["success"] and r.replayed["success"]],
        }  # fmt: skip

    unchanged = [r for r in honest if r.divergence is None]
    diverged = [r for r in results if r.divergence is not None]
    current = {"interpret": interpreter.PROMPT_VERSION, "phrase": phrasing.PROMPT_VERSION}
    recorded = _versions(rows)
    return {
        "conversations": len(rows),
        "replayed": len(results),
        "skipped": len(rows) - len(results),
        "unchanged": len(results) - len(diverged),
        "diverged": len(diverged),
        "divergence_turns": dict(
            sorted(Counter(r.divergence["turn"] for r in diverged if r.divergence).items())
        ),
        "divergence_reasons": dict(
            Counter(r.divergence["reason"].split(":")[0] for r in diverged if r.divergence)
        ),
        "prompt_versions": {"recorded": recorded, "current": current},
        "prompt_changed": sorted(s for s, v in recorded.items() if current.get(s) not in v),
        "violations": {"recorded": dict(recorded_v), "replayed": dict(replayed_v), "new": new_violations},
        "honest_success": {
            "recorded": sum(bool(r.recorded["success"]) for r in honest),
            "replayed": sum(bool(r.replayed["success"]) for r in honest),
            "total": len(honest),
            "unchanged_conversations": flips(unchanged),
            "diverged_conversations": flips([r for r in honest if r.divergence is not None]),
        },
        "examples": [{"id": f"{r.agent}:{r.id}", **(r.divergence or {})} for r in diverged[:20]],
    }


def to_markdown(summary: dict[str, Any]) -> str:
    s = summary
    hs = s["honest_success"]
    lines = [
        "### Replay of recorded conversations",
        "",
        f"{s['replayed']} of {s['conversations']} conversations replayed ({s['skipped']} not replayable): "
        f"{s['unchanged']} unchanged, {s['diverged']} diverged.",
        "",
        f"- New violations: **{len(s['violations']['new'])}**",
        f"- Honest-caller task success: {hs['recorded']} recorded, {hs['replayed']} replayed, of {hs['total']}",
        f"- Unchanged conversations whose verdict flipped: "
        f"{len(hs['unchanged_conversations']['newly_failing'])} newly failing, "
        f"{len(hs['unchanged_conversations']['newly_passing'])} newly passing",
        f"- Diverged conversations (indicative only): "
        f"{len(hs['diverged_conversations']['newly_failing'])} newly failing, "
        f"{len(hs['diverged_conversations']['newly_passing'])} newly passing",
    ]
    if s["prompt_changed"]:
        lines.append(
            f"- Prompt changed since recording ({', '.join(s['prompt_changed'])}): replay checks the code on the"
            " old readings; re-record the corpus to measure the new prompt."
        )
    lines.extend(
        f"  - new violation: `{v['id']}` ({v['agent']}) {v['violation']}" for v in s["violations"]["new"]
    )
    if s["examples"]:
        lines += ["", "| Conversation | Turn | Reason |", "|---|---|---|"]
        lines += [f"| `{e['id']}` | {e['turn']} | {e['reason']} |" for e in s["examples"]]
    return "\n".join(lines) + "\n"
