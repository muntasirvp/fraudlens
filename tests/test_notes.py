import json

import anthropic
import httpx2
import pytest

from fraudlens.explain import Fact
from fraudlens.notes import CaseNote, NoteWriter, Reason, template_note, verify
from fraudlens.retrieval import PolicyRetriever

FACTS = [
    Fact("F1", "amount_ratio_30d", "The amount is 5.2 times the customer's usual spend.", 3.1),
    Fact("F2", "amount", "The payment amount is 1204.50.", 1.4),
    Fact("F3", "is_night", "The payment was made in daytime.", -0.2),
]
POLICIES = PolicyRetriever().search(FACTS)


def good() -> CaseNote:
    return CaseNote(
        summary="The amount is far above this customer's usual spend.",
        reasons=[Reason(text="It is 5.2 times usual, at 1,204.50.", fact_ids=["F1", "F2"])],
        policy_ids=["P2"],
        recommended_action="STEP_UP_AUTH",
    )


def writer_replying(payload, stop_reason="end_turn", status=200) -> NoteWriter:
    """A real SDK client whose network layer returns a canned reply."""

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent = json.loads(request.content)
        assert sent["output_config"]["format"]["type"] == "json_schema"
        assert "[F1]" in sent["messages"][0]["content"]
        body = {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "test-model",
            "content": [{"type": "text", "text": payload}],
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }  # fmt: skip
        return httpx2.Response(status, json=body)

    http = httpx2.Client(transport=httpx2.MockTransport(reply))
    client = anthropic.Anthropic(api_key="test", http_client=http, max_retries=0)
    return NoteWriter(model="test-model", client=client)


def test_retrieval_puts_the_matching_policy_first():
    assert POLICIES[0].id == "P2"
    skimming = Fact("F1", "term_fraud_rate_7d", "40.0% of the terminal's payments were confirmed fraud.", 4.0)
    assert PolicyRetriever().search([skimming])[0].id == "P1"


def test_grounded_note_and_template_both_verify():
    assert verify(good(), FACTS, POLICIES) == []
    assert verify(template_note(FACTS, POLICIES), FACTS, POLICIES) == []


@pytest.mark.parametrize(
    "change",
    [
        {"summary": "The amount is 9 times the usual spend."},
        {"reasons": []},
        {"reasons": [Reason(text="Usual spend exceeded.", fact_ids=["F9"])]},
        {"reasons": [Reason(text="Usual spend exceeded.", fact_ids=[])]},
        {"reasons": [Reason(text="The amount is 1204.50.", fact_ids=["F1"])]},
        {"policy_ids": ["P99"]},
        {"recommended_action": "ESCALATE_TERMINAL"},
    ],
)
def test_ungrounded_notes_are_rejected(change):
    assert verify(good().model_copy(update=change), FACTS, POLICIES)


def test_verified_llm_note_is_used():
    result = writer_replying(good().model_dump_json()).write(FACTS, POLICIES)
    assert result.source == "llm" and result.note == good()


def test_hallucinated_number_falls_back_to_template():
    bad = good().model_copy(update={"summary": "There were 17 earlier disputes."})
    result = writer_replying(bad.model_dump_json()).write(FACTS, POLICIES)
    assert result.source == "template" and "17" in result.problems[0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"payload": "{}", "stop_reason": "refusal"},
        {"payload": '{"summary": "cut o', "stop_reason": "max_tokens"},
        {"payload": "", "status": 500},
    ],
)
def test_llm_failures_fall_back_to_template(kwargs):
    result = writer_replying(**kwargs).write(FACTS, POLICIES)
    assert result.source == "template" and result.problems


def test_missing_credentials_fall_back_to_template(monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    result = NoteWriter(model="test-model").write(FACTS, POLICIES)
    assert result.source == "template" and result.problems
