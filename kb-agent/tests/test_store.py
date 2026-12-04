from pathlib import Path

import pytest

from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import EmbedderMismatch, KnowledgeStore


def test_incremental_indexing_add_unchanged_update_delete(tmp_path: Path, vault: Path) -> None:
    embedder = HashEmbedder(dim=128)
    store = KnowledgeStore(tmp_path / "chroma", "inc_test", embedder)

    r1 = index_vault(vault, store)
    assert r1.added == 6
    assert r1.updated == 0
    assert r1.unchanged == 0
    assert r1.deleted == 0

    r2 = index_vault(vault, store)
    assert r2.added == 0
    assert r2.unchanged == 6
    assert r2.embed_calls == 0

    target = vault / "Наративні структури" / "Time Cave.md"
    target.write_text(target.read_text(encoding="utf-8") + "\nНовий рядок.\n", encoding="utf-8")
    (vault / "Наративні структури" / "Branch and Bottleneck.md").unlink()

    r3 = index_vault(vault, store)
    assert r3.updated == 1
    assert r3.deleted == 1
    assert r3.unchanged == 4


def test_embedder_mismatch_raises(tmp_path: Path, vault: Path) -> None:
    s1 = KnowledgeStore(tmp_path / "chroma", "mismatch_test", HashEmbedder(dim=128))
    index_vault(vault, s1)

    with pytest.raises(EmbedderMismatch):
        KnowledgeStore(tmp_path / "chroma", "mismatch_test", HashEmbedder(dim=64))


def test_tag_filter_search_returns_matching_tag_only(store: KnowledgeStore) -> None:
    hits = store.search("Unity Ink JSON", top_k=4, tag="ink")
    assert len(hits) >= 1
    assert all("ink" in h.tags for h in hits)
