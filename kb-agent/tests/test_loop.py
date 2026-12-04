from agent.loop import run_agent
from kb.tools import KnowledgeTools


def test_agent_loop_search_read_finish(tools: KnowledgeTools) -> None:
    decisions = iter(
        [
            {
                "action": "search_knowledge",
                "arguments": {"query": "Time Cave"},
                "decision_summary": "Search for Time Cave",
            },
            {
                "action": "read_note",
                "arguments": {"path": "Наративні структури/Time Cave.md"},
                "decision_summary": "Read full Time Cave note",
            },
            {
                "action": "finish",
                "arguments": {"answer": "Time Cave є деревоподібною структурою [[Time Cave]]."},
                "decision_summary": "Finish with verified answer",
            },
        ]
    )

    state = run_agent(
        goal="Що таке Time Cave?",
        tools=tools,
        decide=lambda g, obs, step, max_s: next(decisions),
    )
    assert state.finished is True
    assert state.stop_reason == "finished"
    assert state.step == 3
    assert "[[Time Cave]]" in (state.final_answer or "")


def test_agent_loop_recovers_from_rejected_action(tools: KnowledgeTools) -> None:
    decisions = iter(
        [
            {
                "action": "bad_action",
                "arguments": {"x": "y"},
                "decision_summary": "Invalid step",
            },
            {
                "action": "finish",
                "arguments": {"answer": "Виправлено після помилки."},
                "decision_summary": "Finish after error",
            },
        ]
    )

    state = run_agent(
        goal="Тест відновлення",
        tools=tools,
        decide=lambda g, obs, step, max_s: next(decisions),
    )
    assert state.finished is True
    assert state.step == 2
    assert state.trace[0]["observation"].startswith("ERROR:")


def test_agent_loop_stops_at_max_steps(tools: KnowledgeTools) -> None:
    state = run_agent(
        goal="Нескінченний пошук",
        tools=tools,
        decide=lambda g, obs, step, max_s: {
            "action": "search_knowledge",
            "arguments": {"query": "Time Cave"},
            "decision_summary": "Keep searching",
        },
        max_steps=3,
    )
    assert state.finished is False
    assert state.stop_reason == "max_steps"
    assert state.step == 3
