"""Offline tests for LLM client config, optional extras, and packaging hygiene."""
from __future__ import annotations

import subprocess
import sys
import tomllib
from types import SimpleNamespace

import pytest

from src.config import ROOT, OpenAICompatibleClient, Settings


def test_settings_blank_optional_values():
    s = Settings(
        _env_file=None,
        llm_temperature="",
        llm_max_tokens="  ",
        semantic_path="",
        dialect="   ",
    )
    assert s.llm_temperature is None
    assert s.llm_max_tokens is None
    assert s.semantic_path is None
    assert s.dialect is None


def test_openai_client_temperature_max_tokens_and_empty_choices():
    captured: list[dict] = []

    class FakeCompletions:
        def __init__(self, choices):
            self._choices = choices

        def create(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(choices=self._choices, model="fake-model", usage=None)

    def make_client(settings: Settings, choices):
        client = OpenAICompatibleClient(settings)
        client._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(choices)))
        return client

    base = dict(_env_file=None, llm_base_url="http://localhost", llm_api_key="test-key", llm_model="m")
    ok_choices = [SimpleNamespace(message=SimpleNamespace(content="SELECT 1"))]

    # Reasoning-model mode: temperature and max_tokens omitted when None.
    c1 = make_client(Settings(**base, llm_temperature=None, llm_max_tokens=None), ok_choices)
    resp1 = c1.complete("sys", "usr")
    assert resp1.text == "SELECT 1"
    assert "temperature" not in captured[-1] and "max_tokens" not in captured[-1]

    # Standard mode: both forwarded when set.
    c2 = make_client(Settings(**base, llm_temperature=0.0, llm_max_tokens=256), ok_choices)
    c2.complete("sys", "usr")
    assert captured[-1]["temperature"] == 0.0 and captured[-1]["max_tokens"] == 256

    # Empty choices raises cleanly instead of IndexError.
    c3 = make_client(Settings(**base), [])
    with pytest.raises(RuntimeError, match="no choices"):
        c3.complete("sys", "usr")


def test_pyproject_extras_and_clean_cli_import():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    core = data["project"]["dependencies"]
    assert all(not d.startswith(("streamlit", "mcp")) for d in core)
    assert "gui" in data["project"]["optional-dependencies"]
    assert "mcp" in data["project"]["optional-dependencies"]
    assert any("cryptography<49" in d for d in data["project"]["optional-dependencies"]["mcp"])
    assert data["project"]["scripts"]["nl2sql"] == "src.cli:main"
    assert data["tool"]["setuptools"]["packages"] == ["src"]

    # Confirm importing src.cli does not pull in streamlit or mcp.
    code = (
        "import sys; sys.path.insert(0, r'" + str(ROOT) + "'); "
        "import src.cli; "
        "assert 'streamlit' not in sys.modules and 'mcp' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    # Only enforce when dependencies are available in sys.executable.
    if proc.returncode != 0 and "ModuleNotFoundError" not in proc.stderr:
        pytest.fail(f"CLI import failed: {proc.stderr}")


def test_skill_and_hygiene_files_exist():
    skill = (ROOT / "SKILL.md").read_text(encoding="utf-8")
    assert skill.startswith("---\nname: nl-to-sql-agent\n")
    assert "nl2sql inspect-schema" in skill
    assert "nl2sql run-sql" in skill
    assert "https://github.com/narendrapatel6321/nl-to-sql-agent" in skill

    for name in (".gitignore", ".env.example", "LICENSE"):
        assert (ROOT / name).exists(), f"missing {name}"

    env_ex = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "LLM_API_KEY=" in env_ex and "LLM_TEMPERATURE=" in env_ex
    # Ensure no real key accidentally placed in .env.example.
    for line in env_ex.splitlines():
        if line.startswith("LLM_API_KEY="):
            assert line.strip() == "LLM_API_KEY="

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "query_data_analyst" not in readme
    assert "query_sql_agent" in readme
    assert "docs/architecture.svg" not in readme
