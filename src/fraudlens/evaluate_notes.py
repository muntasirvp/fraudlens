"""Measure policy retrieval and, when an LLM is configured, how often its notes pass verification.

python -m fraudlens.evaluate_notes --llm-sample 20
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .notes import NoteWriter
from .retrieval import PolicyRetriever
from .service import FraudService

# The policy each simulated fraud scenario should bring up.
EXPECTED = {1: "P3", 2: "P1", 3: "P2"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--llm-sample", type=int, default=20, help="alerts to send to the LLM (costs money)")
    args = parser.parse_args()

    service = FraudService(args.artifacts)
    retriever, writer = PolicyRetriever(), NoteWriter()
    first = top3 = total = 0
    for alert in service.alerts.values():
        expected = EXPECTED.get(alert["scenario"])
        if expected:
            found = [p.id for p in retriever.search(service.facts(alert))]
            first += found[0] == expected
            top3 += expected in found
            total += 1
    result = {
        "alerts": total,
        "policy_hit@1": round(first / total, 3),
        "policy_hit@3": round(top3 / total, 3),
    }

    if writer.model:
        sample = list(service.alerts.values())[: args.llm_sample]
        outcomes = []
        for alert in sample:
            facts = service.facts(alert)
            outcomes.append(writer.write(facts, retriever.search(facts)))
        result["llm_sample"] = len(sample)
        result["llm_notes_passing_verification"] = sum(o.source == "llm" for o in outcomes)
        result["problems"] = Counter(p for o in outcomes for p in o.problems)
    (args.artifacts / "notes_eval.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
