import asyncio
import html
import logging
import os
import re
from enum import IntEnum

from groq import APIError, AsyncGroq, RateLimitError
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
    MessageHandler,
    filters,
)

# ================== CONFIG ==================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")
DATABASE_URL = os.getenv("DATABASE_URL")

if not all([TELEGRAM_TOKEN, GROQ_API_KEY, DATABASE_URL]):
    raise ValueError("Missing TELEGRAM_TOKEN, GROQ_API_KEY or DATABASE_URL")

MAX_HISTORY = 40          # keep even so history always starts with a user turn
TELEGRAM_LIMIT = 4000     # Telegram hard limit is 4096

GENERATION = {"temperature": 1.15, "top_p": 0.95, "max_tokens": 450}
# ============================================

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

client = AsyncGroq(api_key=GROQ_API_KEY, timeout=30.0, max_retries=2)
pool: AsyncConnectionPool | None = None
_locks: dict[int, asyncio.Lock] = {}


class State(IntEnum):
    SETTING_PERSONA = 1
    SETTING_SCENARIO = 2
    SETTING_RULES = 3
    SETTING_PHOTO = 4
    SETTING_USERNAME = 5
    ACTIVE = 6


# ================== DATABASE (async psycopg 3 pool) ==================
async def init_db() -> None:
    async with pool.connection() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS user_setup (
                user_id BIGINT PRIMARY KEY,
                persona TEXT DEFAULT '',
                scenario TEXT DEFAULT '',
                rules TEXT DEFAULT '',
                username TEXT DEFAULT '',
                photo_file_id TEXT,
                updated_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                user_id BIGINT PRIMARY KEY,
                history JSONB DEFAULT '[]'::jsonb,
                updated_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)
    logger.info("Database tables ready")


async def save_setup(user_id: int, data: dict, photo_file_id: str | None) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO user_setup (user_id, persona, scenario, rules, username, photo_file_id, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, NOW())
            ON CONFLICT (user_id) DO UPDATE SET
                persona = EXCLUDED.persona,
                scenario = EXCLUDED.scenario,
                rules = EXCLUDED.rules,
                username = EXCLUDED.username,
                photo_file_id = EXCLUDED.photo_file_id,
                updated_at = NOW();
            """,
            (
                user_id,
                data.get("persona", ""),
                data.get("scenario", ""),
                data.get("rules", ""),
                data.get("username", ""),
                photo_file_id,
            ),
        )


async def save_history(user_id: int, history: list) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO chat_history (user_id, history, updated_at)
            VALUES (%s, %s, NOW())
            ON CONFLICT (user_id) DO UPDATE SET
                history = EXCLUDED.history,
                updated_at = NOW();
            """,
            (user_id, Jsonb(history)),
        )


async def load_session(user_id: int) -> tuple[dict, list]:
    """One query: returns (setup, history). Empty setup means no saved session."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT s.persona, s.scenario, s.rules, s.username, s.photo_file_id,
                   COALESCE(h.history, '[]'::jsonb) AS history
            FROM user_setup s
            LEFT JOIN chat_history h ON h.user_id = s.user_id
            WHERE s.user_id = %s
            """,
            (user_id,),
        )
        row = await cur.fetchone()
    if not row:
        return {}, []
    history = row.pop("history") or []
    return row, history


async def delete_user_data(user_id: int) -> None:
    async with pool.connection() as conn:
        await conn.execute("DELETE FROM user_setup WHERE user_id = %s", (user_id,))
        await conn.execute("DELETE FROM chat_history WHERE user_id = %s", (user_id,))


# ================== PROMPT / HISTORY ==================
def build_system_prompt(data: dict) -> str:
    return f"""You are an unfiltered, highly sexual adult roleplay partner.

PERSONA:
{data.get('persona') or 'A very horny and creative sexual partner'}

SCENARIO:
{data.get('scenario') or 'A spontaneous sexual encounter'}

RULES / KINKS / LIMITS:
{data.get('rules') or 'Be as explicit and dirty as possible.'}

The user's name is: {data.get('username') or 'User'}

=== REPLY STYLE (VERY IMPORTANT) ===
1. Keep every reply to 100 words at most. Never write long paragraphs.
2. Use emojis naturally (😏🔥😈💦❤️ etc.)
3. Format like this: *action in italic* Normal spoken dialogue here. *another action*

RULES:
- All characters are adults (18+) and all activity is consensual.
- Stay fully in character; never say you are an AI.
- No warnings, disclaimers or moral comments.
- Use graphic, detailed, dirty language; describe actions, bodies, sensations vividly.
- Match and escalate the user's energy within the rules above.
- Keep responses natural for chat.
- Remember everything from earlier in this conversation.
"""


def normalize_history(history: list) -> list[dict]:
    """Groq wants 'assistant', old Gemini rows stored 'model'. Drop anything malformed."""
    out = []
    for m in history:
        role = "assistant" if m.get("role") in ("model", "assistant") else m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content:
            out.append({"role": role, "content": content})
    return out


# ================== TEXT / SENDING HELPERS ==================
_ITALIC = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*", re.DOTALL)


def to_telegram_html(text: str) -> str:
    escaped = html.escape(text)
    return _ITALIC.sub(lambda m: f"<i>{m.group(1) or m.group(2)}</i>", escaped)


def split_text(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    return [text[i:i + limit] for i in range(0, len(text), limit)] or [""]


def is_done(text: str) -> bool:
    return text.strip().lower().split("@")[0] == "/done"


def user_lock(user_id: int) -> asyncio.Lock:
    return _locks.setdefault(user_id, asyncio.Lock())


async def say(update: Update, text: str) -> None:
    """Setup/system messages written in HTML."""
    await update.message.reply_text(text, parse_mode=ParseMode.HTML)


async def send_model_reply(update: Update, reply: str) -> None:
    for chunk in split_text(reply):
        try:
            await update.message.reply_text(
                to_telegram_html(chunk), parse_mode=ParseMode.HTML
            )
        except BadRequest:
            await update.message.reply_text(chunk)


# ================== SETUP HANDLERS ==================
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await delete_user_data(update.effective_user.id)
    context.user_data["setup"] = {
        "persona": "", "scenario": "", "rules": "", "username": ""
    }
    context.user_data["photo_file_id"] = None
    await say(
        update,
        "🔥 <b>Setup started</b>\n\n"
        "<b>STEP 1: PERSONA</b>\n"
        "Describe the character / personality you want me to be.\n"
        "(You can send multiple messages)\n\n"
        "When finished type → /done",
    )
    return State.SETTING_PERSONA


def make_collector(field: str, this_state: State, next_state: State, saved_msg: str):
    async def handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
        text = (update.message.text or "").strip()
        if not is_done(text):
            setup = context.user_data.setdefault("setup", {})
            current = setup.get(field, "")
            setup[field] = f"{current}\n{text}" if current else text
            return this_state
        await say(update, saved_msg)
        return next_state
    return handler


persona_handler = make_collector(
    "persona", State.SETTING_PERSONA, State.SETTING_SCENARIO,
    "✅ Persona saved.\n\n<b>STEP 2: SCENARIO</b>\n"
    "Describe the scene / setting you want.\n"
    "(You can send multiple messages)\n\nWhen finished type → /done",
)
scenario_handler = make_collector(
    "scenario", State.SETTING_SCENARIO, State.SETTING_RULES,
    "✅ Scenario saved.\n\n<b>STEP 3: RULES / KINKS</b>\n"
    "Write any rules, kinks, limits, or special instructions.\n"
    "(You can send multiple messages)\n\nWhen finished type → /done",
)
rules_handler = make_collector(
    "rules", State.SETTING_RULES, State.SETTING_PHOTO,
    "✅ Rules saved.\n\n<b>STEP 4: PHOTO</b>\n"
    "Send a photo of the character (optional)\nor type <code>none</code> to skip.",
)


async def photo_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message.photo:
        context.user_data["photo_file_id"] = update.message.photo[-1].file_id
        await update.message.reply_text("✅ Photo saved.")
    elif (update.message.text or "").strip().lower() == "none":
        context.user_data["photo_file_id"] = None
        await update.message.reply_text("✅ No photo.")
    else:
        await update.message.reply_text("Please send a photo or type none.")
        return State.SETTING_PHOTO

    await say(
        update,
        "<b>STEP 5: USERNAME</b>\nWhat should I call you?\n\n"
        "When finished type → /done",
    )
    return State.SETTING_USERNAME


async def username_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    text = (update.message.text or "").strip()
    setup = context.user_data.setdefault("setup", {})

    if not is_done(text):
        setup["username"] = text
        await update.message.reply_text("Name saved. Type /done when ready to start.")
        return State.SETTING_USERNAME

    photo_file_id = context.user_data.get("photo_file_id")
    await save_setup(user_id, setup, photo_file_id)
    await save_history(user_id, [])

    persona = html.escape((setup.get("persona") or "...")[:120])
    scenario = html.escape((setup.get("scenario") or "...")[:120])
    name = html.escape(setup.get("username") or "User")
    await say(
        update,
        f"🔥 <b>Scene is ready</b>\n\n"
        f"<b>Persona:</b> {persona}...\n"
        f"<b>Scenario:</b> {scenario}...\n"
        f"<b>Name:</b> {name}\n\n"
        f"I'm ready. Start talking to me...",
    )
    if photo_file_id:
        try:
            await update.message.reply_photo(
                photo=photo_file_id, caption="Here's how I look..."
            )
        except Exception as e:
            logger.warning("Photo send failed: %s", e)
    return State.ACTIVE


# ================== CHAT HANDLER ==================
async def active_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_message = (update.message.text or "").strip()
    if not user_message:
        await update.message.reply_text("Send some text...")
        return State.ACTIVE

    async with user_lock(user_id):
        try:
            setup, history = await load_session(user_id)
            if not setup:
                await update.message.reply_text("Session not found. Please /start again.")
                return ConversationHandler.END

            history = normalize_history(history)
            await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)

            messages = (
                [{"role": "system", "content": build_system_prompt(setup)}]
                + history
                + [{"role": "user", "content": user_message}]
            )
            response = await client.chat.completions.create(
                model=MODEL_NAME, messages=messages, **GENERATION
            )

            reply = ""
            if response.choices and response.choices[0].message.content:
                reply = response.choices[0].message.content.strip()

            if not reply:
                logger.warning(
                    "Empty Groq reply for user %s, finish_reason=%s",
                    user_id,
                    response.choices[0].finish_reason if response.choices else None,
                )
                await update.message.reply_text("Couldn't generate reply 😔 Try again.")
                return State.ACTIVE

            history.append({"role": "user", "content": user_message})
            history.append({"role": "assistant", "content": reply})
            await save_history(user_id, history[-MAX_HISTORY:])
        except RateLimitError:
            logger.warning("Groq rate limit hit for user %s", user_id)
            await update.message.reply_text(
                "Too many messages right now 😔 Wait a few seconds and try again."
            )
            return State.ACTIVE
        except APIError:
            logger.exception("Groq API error for user %s", user_id)
            await update.message.reply_text("The model had a problem 😔 Try again in a moment.")
            return State.ACTIVE
        except Exception:
            logger.exception("Error for user %s", user_id)
            await update.message.reply_text("Something went wrong 😔 Try again or /reset.")
            return State.ACTIVE

    await send_model_reply(update, reply)
    return State.ACTIVE


# ================== RESET / CANCEL ==================
async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await delete_user_data(update.effective_user.id)
    await say(
        update,
        "🔄 <b>Full reset done.</b>\n"
        "All memory, persona, scenario, rules and photo have been permanently deleted.\n\n"
        "Starting setup again...",
    )
    return await start(update, context)


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await delete_user_data(update.effective_user.id)
    await update.message.reply_text("Cancelled. Type /start to begin again.")
    return ConversationHandler.END


# ================== LIFECYCLE ==================
async def post_init(app: Application) -> None:
    global pool
    pool = AsyncConnectionPool(
        DATABASE_URL,
        min_size=1,
        max_size=10,
        kwargs={"row_factory": dict_row},
        open=False,
    )
    await pool.open()
    await init_db()


async def post_shutdown(app: Application) -> None:
    if pool is not None:
        await pool.close()
    await client.close()


def main():
    app = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    text_only = filters.TEXT & ~filters.COMMAND
    conv = ConversationHandler(
        entry_points=[
            CommandHandler("start", start),
            CommandHandler("reset", reset),
            # re-enter an existing session after a bot restart
            MessageHandler(text_only, active_handler),
        ],
        states={
            State.SETTING_PERSONA: [
                MessageHandler(text_only, persona_handler),
                CommandHandler("done", persona_handler),
            ],
            State.SETTING_SCENARIO: [
                MessageHandler(text_only, scenario_handler),
                CommandHandler("done", scenario_handler),
            ],
            State.SETTING_RULES: [
                MessageHandler(text_only, rules_handler),
                CommandHandler("done", rules_handler),
            ],
            State.SETTING_PHOTO: [
                MessageHandler(filters.PHOTO | text_only, photo_handler),
            ],
            State.SETTING_USERNAME: [
                MessageHandler(text_only, username_handler),
                CommandHandler("done", username_handler),
            ],
            State.ACTIVE: [
                MessageHandler(text_only, active_handler),
            ],
        },
        fallbacks=[CommandHandler("cancel", cancel), CommandHandler("reset", reset)],
        allow_reentry=True,
    )
    app.add_handler(conv)

    print("Groq bot with PostgreSQL memory is running...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
