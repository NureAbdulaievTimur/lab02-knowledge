from dataclasses import dataclass, field


@dataclass
class AgentState:
    """Mutable state tracked across Observe-Reason-Act-Evaluate loop iterations."""

    goal: str
    observations: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    step: int = 0
    llm_calls: int = 0
    finished: bool = False
    final_answer: str | None = None
    stop_reason: str | None = None
