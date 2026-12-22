# Telegram AI Chatbot (OpenAI API)

An asynchronous Telegram chatbot built with Python that connects the **Telegram Bot API** (`python-telegram-bot`) with the **OpenAI API** (`openai`) for real-time conversational responses.

## Features

- **Per-Chat Context Memory:** Maintains bounded conversation history per Telegram chat (`MAX_HISTORY_TURNS`), isolated across users/chats.
- **Slash Commands:**
  - `/start` — Welcome message and quick usage overview
  - `/help` — List available commands and current active model
  - `/reset` — Clear conversation history for the current chat
  - `/model [name]` — View or switch the active OpenAI model for the current chat
- **Telegram Limit Handling:** Automatically splits replies exceeding Telegram's 4,096-character limit on clean paragraph/line boundaries.
- **Typing Feedback & Error Guarding:** Sends `typing` chat actions during generation and handles API or rate-limit errors cleanly.

## Project Structure

```text
├── bot.py             # Telegram bot handlers, OpenAI integration, and state store
├── tests/
│   └── test_bot.py    # Unit tests for splitting, history store, and mocked handlers
├── .env.example       # Environment variable template
├── pyproject.toml     # Project metadata and dependencies
└── requirements.txt   # Pip-compatible dependency list
```

## Setup & Running Locally

1. **Create your `.env` file** from `.env.example`:

   ```bash
   cp .env.example .env
   ```

   Fill in:
   - `TELEGRAM_BOT_TOKEN` from [@BotFather](https://t.me/BotFather)
   - `OPENAI_API_KEY` from your OpenAI dashboard

2. **Install dependencies & run:**

   Using `uv`:
   ```bash
   uv sync
   uv run python bot.py
   ```

   Or using `pip`:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   python bot.py
   ```

3. **Run tests:**

   ```bash
   uv run pytest
   ```
