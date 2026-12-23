"""Embedding-model tracking and `triz-ai reembed`.

Vectors from different models are not comparable even at the same dimension, so
the store records which model made them and refuses to mix or search across models.
"""

from __future__ import annotations

import sqlite3
import time
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from triz_ai.engine.evaluator import evaluate
from triz_ai.patents.ingest import reembed_patents
from triz_ai.patents.store import (
    _REEMBED_INCOMPLETE,
    Classification,
    EmbeddingModelMismatchError,
    MissingEmbeddingsError,
    Patent,
    PatentStore,
)
from triz_ai.patents.vector import SqliteVecStore

OLD, NEW = "old-model", "new-model"


def _open(path, model=NEW, dimensions=4, **init_kwargs) -> PatentStore:
    store = PatentStore(db_path=path, dimensions=dimensions, embedding_model=model)
    store.init_db(**init_kwargs)
    return store


def _llm(vector=(0.0, 0.0, 0.0, 1.0)) -> MagicMock:
    llm = MagicMock()
    llm.get_embedding.side_effect = lambda _text: list(vector)
    return llm


@pytest.fixture
def db(tmp_path):
    """A database whose two patents were embedded with OLD, plus learned data."""
    path = tmp_path / "patents.db"
    store = _open(path, OLD)
    for pid in ("P1", "P2"):
        store.insert_patent(Patent(id=pid, title=pid), embedding=[1.0, 0.0, 0.0, 0.0])
    store.insert_classification(
        Classification(
            patent_id="P1",
            principle_ids=[1],
            contradiction={"improving": 1, "worsening": 2},
            confidence=0.9,
        )
    )
    store.insert_matrix_observation(1, 2, 3, "P1", 0.9)
    store.close()
    return path


def _forget_model(path) -> None:
    """Make the database look like one written before models were recorded."""
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE embedding_meta")


def test_same_model_searches_normally(db):
    results = _open(db, OLD).search_patents([1.0, 0.0, 0.0, 0.0])
    assert {p.id for p, _ in results} == {"P1", "P2"}


@pytest.mark.parametrize("method", ["search_patents", "search_patents_hybrid"])
def test_search_refuses_vectors_from_another_model(db, method):
    with pytest.raises(EmbeddingModelMismatchError, match="triz-ai reembed") as exc:
        getattr(_open(db), method)([1.0, 0.0, 0.0, 0.0])
    assert OLD in str(exc.value) and NEW in str(exc.value)


def test_search_refuses_vectors_of_unrecorded_origin(db):
    _forget_model(db)
    with pytest.raises(EmbeddingModelMismatchError, match="triz-ai reembed"):
        _open(db).search_patents([1.0, 0.0, 0.0, 0.0])


def test_empty_database_is_not_a_mismatch(tmp_path):
    assert _open(tmp_path / "empty.db").search_patents([1.0, 0.0, 0.0, 0.0]) == []


def test_insert_refuses_to_mix_models_and_writes_nothing(db):
    store = _open(db)
    with pytest.raises(EmbeddingModelMismatchError):
        store.insert_patent(Patent(id="P3", title="P3"), embedding=[0.0, 1.0, 0.0, 0.0])
    assert store.get_patent("P3") is None


def test_evaluate_refuses_mismatched_vectors(db):
    with pytest.raises(EmbeddingModelMismatchError):
        evaluate("idea", "domain", llm_client=_llm(), store=_open(db))


@pytest.mark.parametrize("recorded", [True, False])
def test_reembed_replaces_vectors_and_keeps_learned_data(db, recorded):
    if not recorded:
        _forget_model(db)
    store = _open(db)
    assert reembed_patents(store, _llm(), show_progress=False) == (2, [])

    results = store.search_patents([0.0, 0.0, 0.0, 1.0])
    assert {p.id for p, _ in results} == {"P1", "P2"}
    assert all(distance == pytest.approx(0.0) for _, distance in results)
    assert store.get_classification("P1") is not None
    assert store.get_matrix_observations(min_count=1)


def test_reembed_can_change_dimension(db):
    store = _open(db, dimensions=6, rebuild_embeddings=True)
    vector = [0.0] * 5 + [1.0]
    assert reembed_patents(store, _llm(vector), show_progress=False) == (2, [])
    assert len(store.search_patents(vector)) == 2


def test_reembed_leaves_database_alone_when_model_is_down(db):
    llm = MagicMock()
    llm.get_embedding.side_effect = RuntimeError("model down")
    with pytest.raises(RuntimeError, match="model down"):
        reembed_patents(_open(db), llm, show_progress=False)
    assert len(_open(db, OLD).search_patents([1.0, 0.0, 0.0, 0.0])) == 2


def _llm_rejecting(*bad_ids) -> MagicMock:
    """Embeds every patent except the given ones (patent text starts with its ID)."""

    def embed(text):
        if text.split("\n")[0] in bad_ids:
            raise RuntimeError("input rejected")
        return [0.0, 0.0, 0.0, 1.0]

    llm = MagicMock()
    llm.get_embedding.side_effect = embed
    return llm


def _assert_old_vectors_usable(path) -> None:
    assert len(_open(path, OLD).search_patents([1.0, 0.0, 0.0, 0.0])) == 2


def test_reembed_changes_nothing_when_one_patent_fails(db):
    with pytest.raises(RuntimeError, match=r"(?s)P2.*input rejected.*--skip-failed"):
        reembed_patents(_open(db), _llm_rejecting("P2"), show_progress=False)
    _assert_old_vectors_usable(db)


def test_reembed_skip_failed_leaves_rejected_patents_out(db):
    store = _open(db)
    result = reembed_patents(store, _llm_rejecting("P2"), show_progress=False, skip_failed=True)
    assert result == (1, ["P2"])
    assert [p.id for p, _ in store.search_patents([0.0, 0.0, 0.0, 1.0])] == ["P1"]
    assert store.get_patent("P2") is not None


def test_reembed_retries_a_transient_failure(db):
    calls: dict[str, int] = {}

    def flaky(text):
        calls[text] = calls.get(text, 0) + 1
        if text.startswith("P2") and calls[text] == 1:
            raise RuntimeError("429")
        return [0.0, 0.0, 0.0, 1.0]

    llm = MagicMock()
    llm.get_embedding.side_effect = flaky
    assert reembed_patents(_open(db), llm, show_progress=False) == (2, [])


def test_reembed_skip_failed_still_aborts_when_nothing_embeds(db):
    with pytest.raises(RuntimeError, match="input rejected"):
        reembed_patents(
            _open(db), _llm_rejecting("P1", "P2"), show_progress=False, skip_failed=True
        )
    _assert_old_vectors_usable(db)


def test_reembed_gives_up_early_when_the_model_is_down(tmp_path):
    store = _open(tmp_path / "many.db")
    for i in range(200):
        store.insert_patent(Patent(id=f"P{i}", title=f"P{i}"))

    def down(_text):
        time.sleep(0.005)  # a real call takes time; an instant one would drain the queue
        raise RuntimeError("model down")

    llm = MagicMock()
    llm.get_embedding.side_effect = down
    with pytest.raises(RuntimeError, match="model down"):
        reembed_patents(store, llm, show_progress=False)
    assert llm.get_embedding.call_count < 100


def test_reembed_skip_failed_handles_many_scattered_rejections(tmp_path):
    """On the retry pass every patent has already failed; that is not an outage."""
    store = _open(tmp_path / "many.db")
    for i in range(30):
        store.insert_patent(Patent(id=f"P{i:02}", title=f"P{i:02}"))
    bad = [f"P{i:02}" for i in range(0, 30, 2)]
    result = reembed_patents(store, _llm_rejecting(*bad), show_progress=False, skip_failed=True)
    assert result == (15, bad)


def test_reembed_rejects_wrong_dimension_before_dropping_vectors(db):
    with pytest.raises(ValueError, match=r"6 dimensions.*4"):
        reembed_patents(_open(db), _llm([0.1] * 6), show_progress=False)
    _assert_old_vectors_usable(db)


def test_reembed_aborts_if_patents_were_added_meanwhile(db):
    other = _open(db, OLD)

    def embed(_text):
        if other.get_patent("P3") is None:
            other.insert_patent(Patent(id="P3", title="P3"), embedding=[1.0, 0.0, 0.0, 0.0])
        return [0.0, 0.0, 0.0, 1.0]

    llm = MagicMock()
    llm.get_embedding.side_effect = embed
    # One worker: `other` is shared between embedding calls in this test only.
    with (
        patch("triz_ai.patents.ingest._REEMBED_WORKERS", 1),
        pytest.raises(RuntimeError, match="added.*Run 'triz-ai reembed' again"),
    ):
        reembed_patents(_open(db), llm, show_progress=False)
    assert len(_open(db, OLD).search_patents([1.0, 0.0, 0.0, 0.0])) == 3


def test_insert_never_overwrites_the_incomplete_marker(db):
    """An ingest that passed its check just before a rebuild began must not hide it."""
    store = _open(db, OLD)
    with (
        patch.object(store, "_check_embedding_model"),
        sqlite3.connect(db) as conn,
    ):
        conn.execute("UPDATE embedding_meta SET model = ?", (_REEMBED_INCOMPLETE,))
        conn.commit()
        with pytest.raises(EmbeddingModelMismatchError, match="did not finish"):
            store.insert_patent(Patent(id="P3", title="P3"), embedding=[1.0, 0.0, 0.0, 0.0])
    assert store.get_patent("P3") is None


def test_interrupted_swap_is_refused_until_rerun(db):
    store = _open(db)
    with (
        patch.object(store, "_insert_embedding", side_effect=RuntimeError("disk full")),
        pytest.raises(RuntimeError, match="disk full"),
    ):
        reembed_patents(store, _llm(), show_progress=False)
    with pytest.raises(EmbeddingModelMismatchError, match="did not finish"):
        store.search_patents([0.0, 0.0, 0.0, 1.0])

    reembed_patents(store, _llm(), show_progress=False)
    assert len(store.search_patents([0.0, 0.0, 0.0, 1.0])) == 2


def test_reembed_without_a_known_model_does_not_look_unfinished(db):
    injected = PatentStore(db_path=db, vector_store=SqliteVecStore(db_path=db, dimensions=4))
    injected.init_db()
    reembed_patents(injected, _llm(), show_progress=False)
    with pytest.raises(EmbeddingModelMismatchError, match="unrecorded model"):
        _open(db).search_patents([0.0, 0.0, 0.0, 1.0])


def test_explicit_dimensions_without_a_model_disables_the_check(db):
    """The caller supplies its own vectors, so the configured model is irrelevant."""
    _forget_model(db)
    store = PatentStore(db_path=db, dimensions=4)
    store.init_db()
    assert len(store.search_patents([1.0, 0.0, 0.0, 0.0])) == 2


def test_openai_routing_prefix_is_not_a_different_model(db):
    """One gateway model is 'openai/x' with the litellm extra and 'x' without it."""
    reembed_patents(_open(db, "openai/embedder"), _llm(), show_progress=False)
    assert len(_open(db, "embedder").search_patents([0.0, 0.0, 0.0, 1.0])) == 2


def test_reembed_skip_failed_handles_a_block_of_rejections(tmp_path):
    """Ten bad patents in a row are not an outage if the model still answers."""
    store = _open(tmp_path / "block.db")
    for i in range(30):
        store.insert_patent(Patent(id=f"P{i:02}", title=f"P{i:02}"))
    bad = [f"P{i:02}" for i in range(12)]
    result = reembed_patents(store, _llm_rejecting(*bad), show_progress=False, skip_failed=True)
    assert result == (18, bad)


@pytest.fixture
def unembedded(tmp_path):
    """Patents ingested while the embedding model was down: stored without vectors."""
    store = _open(tmp_path / "unembedded.db")
    for pid in ("P1", "P2"):
        store.insert_patent(Patent(id=pid, title=pid))
    return store


@pytest.mark.parametrize("method", ["search_patents", "search_patents_hybrid"])
def test_search_refuses_when_no_patent_has_an_embedding(unembedded, method):
    with pytest.raises(MissingEmbeddingsError, match="triz-ai reembed"):
        getattr(unembedded, method)([0.0, 0.0, 0.0, 1.0])


def test_evaluate_does_not_call_unembedded_patents_novel(unembedded):
    with pytest.raises(MissingEmbeddingsError):
        evaluate("idea", "domain", llm_client=_llm(), store=unembedded)


def test_search_warns_once_about_partly_embedded_database(unembedded, caplog):
    vector = [0.0, 0.0, 0.0, 1.0]
    unembedded.insert_patent(Patent(id="P3", title="P3"), embedding=vector)
    with caplog.at_level("WARNING", logger="triz_ai.patents.store"):
        for _ in range(2):
            assert [p.id for p, _ in unembedded.search_patents(vector)] == ["P3"]
    (record,) = caplog.records
    assert "2 of 3" in record.getMessage() and "triz-ai reembed" in record.getMessage()


def test_cli_reembed(db, monkeypatch):
    from triz_ai import cli
    from triz_ai import config as cfg_mod

    settings = cfg_mod.load_config().model_copy(deep=True)
    settings.embeddings.model, settings.embeddings.dimensions = NEW, 6
    settings.database.path = str(db)
    monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: settings)
    monkeypatch.setattr(cli, "_get_llm_client", lambda *_a, **_kw: _llm([0.0] * 5 + [1.0]))

    result = CliRunner().invoke(cli.app, ["reembed"])
    assert result.exit_code == 0, result.output
    assert len(_open(db, dimensions=6).search_patents([0.0] * 5 + [1.0])) == 2
