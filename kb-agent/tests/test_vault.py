from pathlib import Path

import pytest

from kb.vault import iter_notes, parse_note, resolve_note_path, strip_wikilinks


def test_parse_note_reads_yaml_tags_aliases_and_wikilinks(vault: Path) -> None:
    notes = {n.path: n for n in iter_notes(vault)}
    assert len(notes) == 6

    tc = notes["Наративні структури/Time Cave.md"]
    assert tc.title == "Time Cave"
    assert "наративні-структури" in tc.tags
    assert "Часова печера" in tc.aliases
    assert "Branch and Bottleneck" in tc.links
    assert tc.metadata.get("updated") is not None


def test_iter_notes_skips_hidden_and_template_dirs(vault: Path) -> None:
    hidden = vault / "_templates" / "Ignored.md"
    hidden.parent.mkdir(parents=True, exist_ok=True)
    hidden.write_text("# Ignored\n", encoding="utf-8")

    dot_dir = vault / ".obsidian" / "Config.md"
    dot_dir.parent.mkdir(parents=True, exist_ok=True)
    dot_dir.write_text("# Dot\n", encoding="utf-8")

    paths = [n.path for n in iter_notes(vault)]
    assert all(not p.startswith("_") and not p.startswith(".") for p in paths)


def test_resolve_note_path_rejects_traversal_and_absolute(vault: Path) -> None:
    with pytest.raises(ValueError):
        resolve_note_path(vault, "../../etc/passwd")

    with pytest.raises(ValueError):
        resolve_note_path(vault, "/etc/passwd")


def test_strip_wikilinks_formats_aliases_and_headings() -> None:
    text = "Див. [[Branch and Bottleneck]] та [[Time Cave#Обмеження|обмеження]]."
    assert strip_wikilinks(text) == "Див. Branch and Bottleneck та обмеження."
