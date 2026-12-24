"""Telegram AI chatbot integrating the Telegram Bot API with any OpenAI-compatible LLM API (Groq default)."""

from __future__ import annotations

import argparse
import logging
import os
from collections import defaultdict
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import APIError, AsyncOpenAI, RateLimitError
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

TELEGRAM_MESSAGE_LIMIT = 4096
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_SYSTEM_PROMPT = "You are a helpful, concise AI assistant running inside Telegram."

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("telegram_bot")


@dataclass(frozen=True)
class BotConfig:
    """Runtime configuration loaded from environment variables."""

    telegram_token: str
    llm_api_key: str
    llm_base_url: str = DEFAULT_BASE_URL
    default_model: str = DEFAULT_MODEL
    max_history_turns: int = 10
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    @classmethod
    def from_env(cls) -> BotConfig:
        load_dotenv()
        telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        llm_api_key = os.getenv("LLM_API_KEY", "").strip()
        if not telegram_token:
            raise ValueError("Missing TELEGRAM_BOT_TOKEN in environment or .env file.")
        if not llm_api_key:
            raise ValueError("Missing LLM_API_KEY in environment or .env file.")

        max_turns_raw = os.getenv("MAX_HISTORY_TURNS", "10").strip()
        max_history_turns = max(1, int(max_turns_raw)) if max_turns_raw.isdigit() else 10
        base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL

        return cls(
            telegram_token=telegram_token,
            llm_api_key=llm_api_key,
            llm_base_url=base_url,
            default_model=os.getenv("LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            max_history_turns=max_history_turns,
            system_prompt=os.getenv("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT).strip()
            or DEFAULT_SYSTEM_PROMPT,
        )


class ConversationStore:
    """Stores bounded per-chat message history and active model selections."""

    def __init__(self, default_model: str = DEFAULT_MODEL, max_turns: int = 10) -> None:
        self.default_model = default_model
        self.max_turns = max(1, max_turns)
        self._history: dict[int, list[dict[str, str]]] = defaultdict(list)
        self._models: dict[int, str] = {}

    def get_model(self, chat_id: int) -> str:
        return self._models.get(chat_id, self.default_model)

    def set_model(self, chat_id: int, model: str) -> None:
        self._models[chat_id] = model.strip()

    def get_history(self, chat_id: int) -> list[dict[str, str]]:
        return list(self._history[chat_id])

    def append_turn(self, chat_id: int, user_text: str, assistant_text: str) -> None:
        history = self._history[chat_id]
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": assistant_text})
        max_messages = self.max_turns * 2
        if len(history) > max_messages:
            self._history[chat_id] = history[-max_messages:]

    def reset(self, chat_id: int) -> None:
        self._history.pop(chat_id, None)


def split_message(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> list[str]:
    """Split text into chunks at or below Telegram's character limit."""
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        window = remaining[:limit]
        split_at = window.rfind("\n\n")
        if split_at <= 0:
            split_at = window.rfind("\n")
        if split_at <= 0:
            split_at = window.rfind(" ")
        if split_at <= 0:
            split_at = limit
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()

    if remaining:
        chunks.append(remaining)
    return chunks


async def generate_reply(
    client: AsyncOpenAI,
    *,
    model: str,
    system_prompt: str,
    history: list[dict[str, str]],
    user_text: str,
) -> str:
    """Call an OpenAI-compatible chat completions endpoint with conversation history."""
    messages = [
        {"role": "system", "content": system_prompt},
        *history,
        {"role": "user", "content": user_text},
    ]
    response = await client.chat.completions.create(model=model, messages=messages)
    content = response.choices[0].message.content
    return (content or "").strip() or "I received an empty response. Please try again."


class TelegramChatbot:
    """Telegram update handlers wired to an OpenAI-compatible LLM backend."""

    def __init__(self, config: BotConfig, client: AsyncOpenAI | None = None) -> None:
        self.config = config
        self.client = client or AsyncOpenAI(
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
        )
        self.store = ConversationStore(
            default_model=config.default_model,
            max_turns=config.max_history_turns,
        )

    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message:
            return
        await update.effective_message.reply_text(
            "Hi! I'm your AI Telegram assistant.\n"
            "Send any message to start chatting, or use /help to see commands."
        )

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message or not update.effective_chat:
            return
        active_model = self.store.get_model(update.effective_chat.id)
        await update.effective_message.reply_text(
            f"Available commands:\n"
            f"/start — Start the bot\n"
            f"/help — Show commands & active model\n"
            f"/reset — Clear conversation history\n"
            f"/model <name> — Switch LLM model (current: {active_model})"
        )

    async def reset_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message or not update.effective_chat:
            return
        self.store.reset(update.effective_chat.id)
        await update.effective_message.reply_text("Conversation history cleared.")

    async def model_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message or not update.effective_chat:
            return
        chat_id = update.effective_chat.id
        if not context.args:
            await update.effective_message.reply_text(
                f"Active model: {self.store.get_model(chat_id)}\nUsage: /model {DEFAULT_MODEL}"
            )
            return

        new_model = context.args[0].strip()
        self.store.set_model(chat_id, new_model)
        await update.effective_message.reply_text(f"Switched model to: {new_model}")

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        chat = update.effective_chat
        if not message or not chat or not message.text:
            return

        user_text = message.text.strip()
        if not user_text:
            return

        await context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING)
        model = self.store.get_model(chat.id)
        history = self.store.get_history(chat.id)

        try:
            reply_text = await generate_reply(
                self.client,
                model=model,
                system_prompt=self.config.system_prompt,
                history=history,
                user_text=user_text,
            )
        except RateLimitError:
            await message.reply_text("LLM rate limit reached. Please wait a moment and try again.")
            return
        except APIError as exc:
            logger.exception("LLM API error")
            await message.reply_text(f"LLM API error: {exc.message}")
            return
        except Exception:
            logger.exception("Unexpected failure while handling message")
            await message.reply_text("Something went wrong generating a response. Please try again.")
            return

        self.store.append_turn(chat.id, user_text, reply_text)
        for chunk in split_message(reply_text):
            await message.reply_text(chunk)

    def build_application(self) -> Application:
        app = ApplicationBuilder().token(self.config.telegram_token).build()
        app.add_handler(CommandHandler("start", self.start_command))
        app.add_handler(CommandHandler("help", self.help_command))
        app.add_handler(CommandHandler("reset", self.reset_command))
        app.add_handler(CommandHandler("model", self.model_command))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message))
        return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AI Telegram chatbot.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate imports and configuration without connecting to Telegram.",
    )
    args = parser.parse_args()

    config = BotConfig.from_env()
    if args.check:
        logger.info(
            "Configuration verified (base_url=%s, model=%s, max_turns=%d).",
            config.llm_base_url,
            config.default_model,
            config.max_history_turns,
        )
        return

    bot = TelegramChatbot(config)
    logger.info(
        "Starting Telegram bot polling (base_url=%s, model=%s)...",
        config.llm_base_url,
        config.default_model,
    )
    bot.build_application().run_polling()


if __name__ == "__main__":
    main()
