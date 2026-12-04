import shutil
from pathlib import Path

import pytest

from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import KnowledgeStore
from kb.tools import KnowledgeTools

FIXTURE_VAULT = Path(__file__).resolve().parent / "vault"


@pytest.fixture()
def vault(tmp_path: Path) -> Path:
    """Return a mutable copy of tests/vault/ in tmp_path."""
    dest = tmp_path / "vault"
    shutil.copytree(FIXTURE_VAULT, dest)
    return dest


@pytest.fixture()
def store(tmp_path: Path, vault: Path) -> KnowledgeStore:
    """Return an indexed KnowledgeStore using offline HashEmbedder."""
    embedder = HashEmbedder(dim=128)
    s = KnowledgeStore(
        chroma_path=tmp_path / "chroma",
        collection_name="test_kb",
        embedder=embedder,
    )
    index_vault(vault, s, chunk_chars=1200)
    return s


@pytest.fixture()
def tools(vault: Path, store: KnowledgeStore) -> KnowledgeTools:
    """Return KnowledgeTools wired to the offline test vault and store."""
    return KnowledgeTools(
        vault_path=vault,
        store=store,
        top_k=4,
        max_distance=0.95,
    )
