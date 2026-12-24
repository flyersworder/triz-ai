"""Tests for configuration loading."""


def test_default_config():
    from triz_ai.config import Settings

    s = Settings()
    assert s.llm.default_model == "openrouter/deepseek/deepseek-v4.1-flash-1214"
    assert s.embeddings.model == "openrouter/qwen/qwen3-embedding-8b"
    assert s.embeddings.dimensions == 768
    assert s.evolution.review_threshold == 0.7


def test_default_database_path():
    from triz_ai.config import Settings

    s = Settings()
    assert s.database.path == "~/.triz-ai/patents.db"


def test_evolution_auto_classify_default():
    from triz_ai.config import Settings

    s = Settings()
    assert s.evolution.auto_classify is True


def test_evolution_config_self_evolution_defaults():
    from triz_ai.config import EvolutionConfig

    config = EvolutionConfig()
    assert config.consolidation_interval == 25
    assert config.retention_days == 180
    assert config.source_confidence_weight == 0.6


def test_settings_of_the_removed_deep_mode_are_ignored(tmp_path, monkeypatch):
    """Config files from before 0.24.0 must still load."""
    path = tmp_path / "config.yaml"
    path.write_text(
        "llm:\n  deep_model: o3\n  reasoning_effort: high\n  deep_request_timeout: 900\n"
        "  deep_max_output_tokens: 20000\n  request_timeout: 77\n"
    )
    monkeypatch.setenv("TRIZ_AI_CONFIG", str(path))
    from triz_ai.config import load_config

    llm = load_config().llm
    assert llm.request_timeout == 77
    assert not hasattr(llm, "deep_model")
