from pathlib import Path

from kb.store import KnowledgeStore
from kb.tools import NOT_FOUND, KnowledgeTools


def test_search_knowledge_returns_not_found_when_over_threshold(
    vault: Path, store: KnowledgeStore
) -> None:
    strict_tools = KnowledgeTools(vault_path=vault, store=store, top_k=4, max_distance=0.01)
    assert strict_tools.search_knowledge("Абсолютно сторонній запит про борщ") == NOT_FOUND


def test_search_knowledge_formats_fragment_xml(tools: KnowledgeTools) -> None:
    res = tools.search_knowledge("Time Cave")
    assert '<fragment source="[[' in res
    assert 'path="' in res
    assert 'distance="' in res


def test_read_note_rejects_traversal_and_missing(tools: KnowledgeTools) -> None:
    assert tools.read_note("../../etc/passwd").startswith("ERROR:")
    assert tools.read_note("/etc/passwd").startswith("ERROR:")
    assert tools.read_note("Неіснуюча/Нотатка.md") == NOT_FOUND
    ok = tools.read_note("Наративні структури/Time Cave.md")
    assert ok.startswith('<note source="[[Time Cave]]"')
