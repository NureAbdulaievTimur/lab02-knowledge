from kb.chunker import chunk_note, split_sections
from kb.vault import Note


def test_split_sections_ignores_headings_inside_code_blocks() -> None:
    body = (
        "## Перший розділ\n"
        "Текст першого розділу.\n\n"
        "```python\n"
        "# Це коментар, а не заголовок\n"
        "## І це теж коментар\n"
        "```\n\n"
        "## Другий розділ\n"
        "Текст другого розділу.\n"
    )
    sections = split_sections(body)
    headings = [h for h, _ in sections]
    assert headings == ["Перший розділ", "Другий розділ"]
    assert "# Це коментар" in sections[0][1]


def test_chunk_note_packs_long_sections_and_formats_ids() -> None:
    long_para = "Абзац тексту для перевірки розбиття. " * 25
    body = f"## Довгий розділ\n{long_para}\n\n{long_para}"
    note = Note(
        path="Test/Long.md",
        title="Long Note",
        tags=["unity", "ink"],
        aliases=[],
        links=["Other"],
        body=body,
        content_hash="abc",
        metadata={},
    )
    chunks = chunk_note(note, max_chars=400)
    assert len(chunks) >= 2
    assert chunks[0].id == "Test/Long.md::1"
    assert chunks[1].id == "Test/Long.md::2"
    assert "Title: Long Note" in chunks[0].embed_text
    assert "Tags: unity, ink" in chunks[0].embed_text
