import time
from typing import Callable

from agent.errors import DecisionError
from agent.reasoning import get_decision
from agent.state import AgentState
from agent.validator import validate_decision
from kb.tools import KnowledgeTools

MAX_STEPS = 8
MAX_OBSERVATION_CHARS = 6000

DecideFn = Callable[[str, list[str], int, int], dict]


def execute_action(decision: dict, state: AgentState, tools: KnowledgeTools) -> str:
    """Dispatch a validated decision to the corresponding KB tool or finish handler."""
    action = decision["action"]
    arguments = decision["arguments"]

    if action == "search_knowledge":
        return tools.search_knowledge(
            query=arguments["query"],
            tag=arguments.get("tag"),
        )

    if action == "read_note":
        return tools.read_note(path=arguments["path"])

    if action == "finish":
        state.finished = True
        state.final_answer = arguments["answer"]
        state.stop_reason = "finished"
        return "FINISH"

    raise DecisionError(f"Unsupported action: {action}")


def print_step(record: dict) -> None:
    """Print a concise single-step summary to stdout."""
    step_num = record["step"]
    action = record.get("action") or "error"
    summary = record.get("decision_summary") or record.get("error") or ""
    elapsed = record.get("elapsed_sec", 0.0)
    print(f"[Step {step_num}] action={action} ({elapsed:.2f}s) - {summary}")


def _truncate_observation(text: str, limit: int = MAX_OBSERVATION_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[observation truncated]"


def run_agent(
    goal: str,
    tools: KnowledgeTools,
    decide: DecideFn = get_decision,
    max_steps: int = MAX_STEPS,
) -> AgentState:
    """Run the Observe-Reason-Act-Evaluate loop until finished or max_steps is reached."""
    state = AgentState(goal=goal)

    while not state.finished:
        if state.step >= max_steps:
            state.stop_reason = "max_steps"
            break

        step_start = time.perf_counter()
        state.step += 1
        state.llm_calls += 1

        record: dict = {
            "step": state.step,
            "action": None,
            "arguments": None,
            "decision_summary": None,
            "observation": None,
            "error": None,
            "elapsed_sec": 0.0,
        }

        try:
            decision = decide(state.goal, state.observations, state.step - 1, max_steps)
            validate_decision(decision)
            record["action"] = decision["action"]
            record["arguments"] = decision["arguments"]
            record["decision_summary"] = decision.get("decision_summary", "")

            observation = execute_action(decision, state, tools)
            observation = _truncate_observation(observation)
            record["observation"] = observation
            if not state.finished:
                state.observations.append(observation)
        except DecisionError as exc:
            err_msg = f"ERROR: {exc}"
            record["error"] = str(exc)
            record["observation"] = err_msg
            state.observations.append(err_msg)

        record["elapsed_sec"] = round(time.perf_counter() - step_start, 4)
        state.trace.append(record)
        print_step(record)

    return state
