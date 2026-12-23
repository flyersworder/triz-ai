"""Embedding-model tracking and `triz-ai reembed`.

Vectors from different models are not comparable even at the same dimension, so
the store records which model made them and refuses to mix or search across models.
"""

from __future__ import annotations

import sqlite3
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from triz_ai.engine.evaluator import evaluate
from triz_ai.patents.ingest import reembed_patents
from triz_ai.patents.store import (
    Classification,
    EmbeddingModelMismatchError,
    Patent,
    PatentStore,
)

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
    assert reembed_patents(store, _llm(), show_progress=False) == 2

    results = store.search_patents([0.0, 0.0, 0.0, 1.0])
    assert {p.id for p, _ in results} == {"P1", "P2"}
    assert all(distance == pytest.approx(0.0) for _, distance in results)
    assert store.get_classification("P1") is not None
    assert store.get_matrix_observations(min_count=1)


def test_reembed_can_change_dimension(db):
    store = _open(db, dimensions=6, rebuild_embeddings=True)
    vector = [0.0] * 5 + [1.0]
    assert reembed_patents(store, _llm(vector), show_progress=False) == 2
    assert len(store.search_patents(vector)) == 2


def test_reembed_leaves_database_alone_when_model_is_down(db):
    llm = MagicMock()
    llm.get_embedding.side_effect = RuntimeError("model down")
    with pytest.raises(RuntimeError, match="model down"):
        reembed_patents(_open(db), llm, show_progress=False)
    assert len(_open(db, OLD).search_patents([1.0, 0.0, 0.0, 0.0])) == 2


def test_interrupted_reembed_is_refused_until_rerun(db):
    store = _open(db)

    def dies_midway():
        yield "P1", [0.0, 0.0, 0.0, 1.0]
        raise RuntimeError("connection lost")

    with pytest.raises(RuntimeError, match="connection lost"):
        store.replace_all_embeddings(dies_midway())
    with pytest.raises(EmbeddingModelMismatchError, match="did not finish"):
        store.search_patents([0.0, 0.0, 0.0, 1.0])

    reembed_patents(store, _llm(), show_progress=False)
    assert len(store.search_patents([0.0, 0.0, 0.0, 1.0])) == 2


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
