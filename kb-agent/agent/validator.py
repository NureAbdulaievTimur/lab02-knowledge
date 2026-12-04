from agent.errors import DecisionError

ALLOWED_ACTIONS: dict[str, dict[str, set[str]]] = {
    "search_knowledge": {"required": {"query"}, "optional": {"tag"}},
    "read_note": {"required": {"path"}, "optional": set()},
    "finish": {"required": {"answer"}, "optional": set()},
}


def validate_decision(decision: dict) -> None:
    """Validate that a parsed decision has an allowed action and valid string arguments."""
    if not isinstance(decision, dict):
        raise DecisionError("Decision must be a JSON object.")

    action = decision.get("action")
    if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
        allowed = ", ".join(sorted(ALLOWED_ACTIONS.keys()))
        raise DecisionError(f"Unknown or invalid action '{action}'. Allowed actions: {allowed}.")

    arguments = decision.get("arguments")
    if not isinstance(arguments, dict):
        raise DecisionError("Field 'arguments' must be a JSON object.")

    spec = ALLOWED_ACTIONS[action]
    required_keys = spec["required"]
    allowed_keys = required_keys | spec["optional"]

    missing = required_keys - set(arguments.keys())
    if missing:
        raise DecisionError(
            f"Missing required argument(s) for '{action}': {', '.join(sorted(missing))}."
        )

    extra = set(arguments.keys()) - allowed_keys
    if extra:
        raise DecisionError(
            f"Unexpected argument(s) for '{action}': {', '.join(sorted(extra))}."
        )

    for key, val in arguments.items():
        if not isinstance(val, str) or not val.strip():
            raise DecisionError(
                f"Argument '{key}' for '{action}' must be a non-empty string."
            )
