import pytest

from agent.errors import DecisionError
from agent.validator import validate_decision


def test_validator_accepts_valid_actions() -> None:
    validate_decision({"action": "search_knowledge", "arguments": {"query": "Ink Unity"}})
    validate_decision(
        {"action": "search_knowledge", "arguments": {"query": "Ink", "tag": "unity"}}
    )
    validate_decision({"action": "read_note", "arguments": {"path": "Наративні структури/Time Cave.md"}})
    validate_decision({"action": "finish", "arguments": {"answer": "Готова відповідь."}})


@pytest.mark.parametrize(
    "bad_decision",
    [
        {"action": "unknown_tool", "arguments": {"query": "test"}},
        {"action": "search_knowledge", "arguments": {}},
        {"action": "search_knowledge", "arguments": {"query": "   "}},
        {"action": "search_knowledge", "arguments": {"query": "ok", "tag": ""}},
        {"action": "search_knowledge", "arguments": {"query": "ok", "extra": "x"}},
        {"action": "read_note", "arguments": {"query": "wrong_key"}},
        {"action": "finish", "arguments": {"answer": ""}},
    ],
)
def test_validator_rejects_invalid_decisions(bad_decision: dict) -> None:
    with pytest.raises(DecisionError):
        validate_decision(bad_decision)
