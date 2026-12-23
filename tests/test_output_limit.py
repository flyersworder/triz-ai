"""Models that allow less output than the configured budget."""

import pytest
from pydantic import BaseModel

from triz_ai.llm import client as client_module
from triz_ai.llm.client import LLMClient, ProviderUnavailableError, TrizAIError

litellm = pytest.importorskip("litellm")


class Answer(BaseModel):
    ok: bool


OPENAI = (
    "max_tokens is too large: {asked}. This model supports at most {limit} completion "
    "tokens, whereas you provided {asked}."
)
ANTHROPIC = (
    "max_tokens: {asked} > {limit}, which is the maximum allowed number of output tokens "
    "for claude-3-5-sonnet-20241022"
)
VERTEX = "maxOutputTokens value of {asked} but the supported range is 1 to {limit}"


@pytest.fixture
def provider(monkeypatch):
    """A provider that rejects budgets above its limit, and the budgets it was sent."""

    def install(limit, message, status=litellm.BadRequestError):
        sent = []

        def completion(**kwargs):
            asked = kwargs["max_completion_tokens"]
            sent.append(asked)
            if asked > limit:
                raise status(message.format(asked=asked, limit=limit), "model", "provider")
            return litellm.mock_completion("m", [], mock_response='{"ok": true}')

        monkeypatch.setattr(client_module.litellm, "completion", completion)
        return sent

    return install


@pytest.mark.parametrize(
    ("limit", "message", "expected"),
    [
        (16384, OPENAI, [32768, 16384]),
        (8192, ANTHROPIC, [32768, 16384, 8192]),
        (8192, VERTEX, [32768, 16384, 8192]),
    ],
)
def test_budget_is_lowered_until_the_model_accepts_it(provider, limit, message, expected):
    sent = provider(limit, message)
    assert LLMClient()._complete("s", "u", Answer, max_tokens=32768).ok
    assert sent == expected


def test_other_bad_requests_do_not_lower_the_budget(provider):
    sent = provider(0, "Invalid schema for response_format")
    with pytest.raises(TrizAIError, match="Invalid schema"):
        LLMClient()._complete("s", "u", Answer, max_tokens=32768)
    assert set(sent) == {32768}


def test_lowering_the_budget_gives_up(provider):
    sent = provider(0, OPENAI)
    with pytest.raises(TrizAIError, match="too large"):
        LLMClient()._complete("s", "u", Answer, max_tokens=8192)
    assert min(sent) >= 1024


@pytest.mark.parametrize(
    "error",
    [
        litellm.Timeout("slow", "m", "p"),
        litellm.APIConnectionError("down", "p", "m"),
        litellm.AuthenticationError("bad key", "p", "m"),
        litellm.RateLimitError("busy", "p", "m"),
    ],
)
def test_outages_are_told_apart(monkeypatch, error):
    def completion(**_):
        raise error

    monkeypatch.setattr(client_module.litellm, "completion", completion)
    with pytest.raises(ProviderUnavailableError):
        LLMClient()._complete("s", "u", Answer)
