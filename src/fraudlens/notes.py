"""Grounded case notes: LLM drafts, code verifies, a template takes over on any failure."""

from __future__ import annotations

import os
import re
from typing import Literal

import anthropic
from pydantic import BaseModel, ValidationError

from .explain import Fact
from .retrieval import Policy

Action = Literal["HOLD_PAYMENT", "STEP_UP_AUTH", "ESCALATE_TERMINAL", "APPROVE_AND_MONITOR"]

SYSTEM = """You draft short case notes for fraud analysts.
Use only the numbered facts and policy sections supplied by the user.
- Every reason must cite the ids of the facts that support it.
- Copy numbers exactly as written. Do not calculate, round or estimate new ones.
- Put no fact or policy ids in the summary or reason text; use the id fields.
- Recommend one action that a cited policy section lists.
- A model score is a reason to investigate, not proof. Never state that the customer
  committed fraud.
Write the summary in at most two sentences and give two to four reasons."""


class Reason(BaseModel):
    text: str
    fact_ids: list[str]


class CaseNote(BaseModel):
    summary: str
    reasons: list[Reason]
    policy_ids: list[str]
    recommended_action: Action


class NoteResult(BaseModel):
    note: CaseNote
    source: Literal["llm", "template"]
    problems: list[str] = []


def _numbers(text: str) -> set[float]:
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return {float(n.replace(",", "")) for n in found}


def verify(note: CaseNote, facts: list[Fact], policies: list[Policy]) -> list[str]:
    """Return every grounding problem; an empty list means the note is safe to show."""
    fact_text = {f.id: f.text for f in facts}
    by_id = {p.id: p for p in policies}
    problems = []
    if not note.reasons:
        problems.append("the note gives no reasons")

    extra = _numbers(note.summary) - _numbers(" ".join(fact_text.values()))
    if extra:
        problems.append(f"summary uses numbers not in the evidence: {sorted(extra)}")
    for i, reason in enumerate(note.reasons, start=1):
        unknown = [f for f in reason.fact_ids if f not in fact_text]
        if unknown or not reason.fact_ids:
            problems.append(f"reason {i} cites missing facts: {unknown or 'none given'}")
        cited = " ".join(fact_text.get(f, "") for f in reason.fact_ids)
        extra = _numbers(reason.text) - _numbers(cited)
        if extra:
            problems.append(f"reason {i} uses numbers not in its cited facts: {sorted(extra)}")

    unknown = [p for p in note.policy_ids if p not in by_id]
    if unknown or not note.policy_ids:
        problems.append(f"note cites missing policies: {unknown or 'none given'}")
    allowed = {a for p in note.policy_ids if p in by_id for a in by_id[p].actions}
    if note.recommended_action not in allowed:
        problems.append(f"{note.recommended_action} is not allowed by the cited policies")
    return problems


def template_note(facts: list[Fact], policies: list[Policy]) -> CaseNote:
    """Deterministic note, used without an LLM or when the draft fails verification."""
    raising = [f for f in facts if f.contribution > 0] or facts
    policy = policies[0]
    return CaseNote(
        summary=f"The model flagged this payment for review. Closest policy: {policy.title}.",
        reasons=[Reason(text=f.text, fact_ids=[f.id]) for f in raising[:3]],
        policy_ids=[policy.id],
        recommended_action=policy.actions[0],
    )


def build_prompt(facts: list[Fact], policies: list[Policy]) -> str:
    fact_lines = "\n".join(
        f"[{f.id}] ({'raises' if f.contribution > 0 else 'lowers'} risk) {f.text}" for f in facts
    )
    policy_lines = "\n".join(
        f"[{p.id}] {p.title}. Actions: {', '.join(p.actions)}. {p.text}" for p in policies
    )
    return f"<facts>\n{fact_lines}\n</facts>\n<policies>\n{policy_lines}\n</policies>"


class NoteWriter:
    """Uses an LLM only when FRAUDLENS_LLM_MODEL is set; otherwise writes template notes."""

    def __init__(self, model: str | None = None, client: anthropic.Anthropic | None = None):
        self.model = model or os.getenv("FRAUDLENS_LLM_MODEL")
        self.client = client
        if self.model and self.client is None:
            self.client = anthropic.Anthropic(timeout=60.0)

    def write(self, facts: list[Fact], policies: list[Policy]) -> NoteResult:
        fallback = template_note(facts, policies)
        if not self.model:
            return NoteResult(note=fallback, source="template")
        try:
            note = self._draft(facts, policies)
        except (anthropic.AnthropicError, ValidationError, RuntimeError, TypeError) as error:
            # TypeError is what the SDK raises when no credentials are configured.
            return NoteResult(
                note=fallback, source="template", problems=[f"LLM call failed: {type(error).__name__}"]
            )
        problems = verify(note, facts, policies)
        if problems:
            return NoteResult(note=fallback, source="template", problems=problems)
        return NoteResult(note=note, source="llm")

    def _draft(self, facts: list[Fact], policies: list[Policy]) -> CaseNote:
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=8_000,
            system=SYSTEM,
            messages=[{"role": "user", "content": build_prompt(facts, policies)}],
            output_format=CaseNote,
        )
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise RuntimeError(f"no usable output: {response.stop_reason}")
        return response.parsed_output
