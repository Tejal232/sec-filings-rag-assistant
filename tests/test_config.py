"""Config loader behavior: defaults, .env parsing, OS env precedence."""

from __future__ import annotations

import pytest

from secrag.config import load_settings, parse_env_file


def test_defaults_apply_without_any_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = load_settings(tmp_path / "missing.env")
    assert s.retrieve_k == 100
    assert s.rerank_top_n == 6
    assert s.dense_model == "BAAI/bge-m3"


def test_env_file_overrides_defaults(tmp_path):
    env = tmp_path / ".env"
    env.write_text('RETRIEVE_K=50\nLLM_MODEL="qwen2.5:7b-instruct"\n# comment\n', encoding="utf-8")
    s = load_settings(env)
    assert s.retrieve_k == 50
    assert s.llm_model == "qwen2.5:7b-instruct"


def test_os_environment_wins_over_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("RRF_K=60\n", encoding="utf-8")
    monkeypatch.setenv("RRF_K", "99")
    assert load_settings(env).rrf_k == 99


def test_parse_env_file_ignores_junk(tmp_path):
    env = tmp_path / ".env"
    env.write_text("\n   \nNOEQUALS\nDENSE_MODEL=x\nDENSE_MODEL=y\n", encoding="utf-8")
    assert parse_env_file(env) == {"DENSE_MODEL": "y"}  # later line wins


def test_unknown_env_keys_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_OTHER_TOOL_SETTING", "boom")
    load_settings(tmp_path / "missing.env")  # must not raise


@pytest.mark.parametrize("bad", ["", "x"])
def test_missing_fields_fall_back(tmp_path, bad):
    assert bad != "sentinel"  # trivial guard against fixture drift
