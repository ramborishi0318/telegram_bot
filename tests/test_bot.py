"""Unit tests for the provider-agnostic Telegram AI chatbot."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bot import (
    DEFAULT_MODEL,
    TELEGRAM_MESSAGE_LIMIT,
    BotConfig,
    ConversationStore,
    TelegramChatbot,
    split_message,
)


def test_split_message_preserves_short_text():
    assert split_message("Hello world") == ["Hello world"]


def test_split_message_breaks_long_text_under_limit():
    text = ("Line of text for testing Telegram limits.\n" * 160).strip()
    chunks = split_message(text, limit=400)
    assert len(chunks) > 1
    assert all(len(c) <= 400 for c in chunks)
    assert "".join(c.replace("\n", "") for c in chunks) == text.replace("\n", "")


def test_split_message_handles_unbroken_token():
    text = "x" * (TELEGRAM_MESSAGE_LIMIT + 100)
    chunks = split_message(text)
    assert len(chunks) == 2
    assert len(chunks[0]) == TELEGRAM_MESSAGE_LIMIT
    assert len(chunks[1]) == 100


def test_conversation_store_trims_and_resets():
    store = ConversationStore(default_model=DEFAULT_MODEL, max_turns=2)
    store.append_turn(1, "q1", "a1")
    store.append_turn(1, "q2", "a2")
    store.append_turn(1, "q3", "a3")

    history = store.get_history(1)
    assert len(history) == 4
    assert [m["content"] for m in history] == ["q2", "a2", "q3", "a3"]

    store.set_model(1, "openai/gpt-oss-120b")
    assert store.get_model(1) == "openai/gpt-oss-120b"

    store.reset(1)
    assert store.get_history(1) == []


@pytest.mark.asyncio
async def test_handle_message_calls_llm_and_replies():
    mock_choice = SimpleNamespace(message=SimpleNamespace(content="Hello from Groq!"))
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(choices=[mock_choice])
    )

    cfg = BotConfig(telegram_token="test-token", llm_api_key="test-key")
    chatbot = TelegramChatbot(cfg, client=mock_client)

    message = SimpleNamespace(text="Hi bot", reply_text=AsyncMock())
    update = SimpleNamespace(
        effective_message=message,
        effective_chat=SimpleNamespace(id=42),
    )
    context = SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock()))

    await chatbot.handle_message(update, context)

    context.bot.send_chat_action.assert_awaited_once()
    mock_client.chat.completions.create.assert_awaited_once()
    message.reply_text.assert_awaited_once_with("Hello from Groq!")
    assert len(chatbot.store.get_history(42)) == 2
