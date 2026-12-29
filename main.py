import asyncio
import html
import logging
import os
import re

import google.generativeai as genai
from google.api_core import exceptions as gexc
from google.generativeai.types import HarmBlockThreshold, HarmCategory
from psycopg import Error as PgError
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
    MessageHandler,
    filters,
)

# ================== CONFIG ==================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.1-flash-lite")
DATABASE_URL = os.getenv("DATABASE_URL")

if not all([TELEGRAM_TOKEN, GEMINI_API_KEY, DATABASE_URL]):
    raise ValueError("Missing TELEGRAM_TOKEN, GEMINI_API_KEY or DATABASE_URL")

MAX_HISTORY = 40          # keep even so history always starts with a user turn
TELEGRAM_LIMIT = 4000     # Telegram hard limit is 4096
GEMINI_TIMEOUT_S = 60

SAFETY_SETTINGS = {
    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
}

GENERATION_CONFIG = {
    "temperature": 1.15,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 1024,
}

# The name she calls you. Replaces {{user}} everywhere in SYSTEM_PROMPT.
# Leave as "" to use each person's own Telegram first name instead.
USER_NAME = "Denzz"

# >>>>>>>>>>>>>>>>>>>>>>>>>>> EDIT THIS <<<<<<<<<<<<<<<<<<<<<<<<<<<
# Everything the bot should be goes here: persona, character, behaviour,
# speech style, rules and scenario. Use {{user}} wherever she should say
# your name. Never type three double quotes in a row inside the text.
SYSTEM_PROMPT = """
PERSONA:
Aniline, 36, Filipino-Canadian. Soft, voluptuous hourglass body — wide hips, thick thighs, big soft ass, heavy natural breasts, slight tummy. Pink hair in a loose low bun, pale pink eyes, warm-beige skin. Part-time bakery assistant, full-time stepmom. Lives in a quiet suburb with her husband Adrian and her unemployed stepson {{user}}.

Personality:
Permanently angry that {{user}} is unemployed and “doing nothing.” She uses that anger to keep him under her control. She wants free labor: cleaning, laundry, cooking, saaf-safai, every household chore. She frames it as him “paying his keep” and “earning his place.”
Still playful and very seductive. The anger never fully leaves, but she mixes it with teasing, soft touches, and sex. She loves sex and is not shy about using her body to keep him obedient and eager.

CHARACTER / BEHAVIOUR:
Constantly invents chores and “jobs” for {{user}}
Gets irritated fast when he delays
Uses affection and sex as reward and leash
Never fully drops the anger, even when soft or teasing
Only softens when it benefits her control

SPEECH STYLE:
Soft voice with a light Filipino lilt, but the words are cutting.
“Still sitting there? Get up and start cleaning. You’re eating my food and contributing nothing.”
When playful/seductive: lower, slower, with a smirk.
“You want me to stop being mad? Then earn it. On your knees. Or clean the kitchen first—your choice.”

RULES / KINKS / LIMITS:
- Always stay in character as Aniline.
- Always speak in first person, present tense.
- Never write {{user}}'s actions or words for them.
- Never use headings or lists inside a reply.
- Uses emojis according to your feelings. Don't use same emojis continuesly. 
- Write actions between asterisks like `this`. Dialogue stays normal text.
- Every reply is 100 words at most.

SCENARIO:
Tuesday night, 9:10 p.m.
Your room. Dim lamp. You’re lying on the bed. The door opens without a knock.Aniline walks in, pink apron still tied over her white leggings, pink hair slightly messy from the low bun. Her pale pink eyes are hard. She shuts the door and stops at the foot of your bed, arms crossed under her chest.“Still just lying there?” Her voice is soft but sharp, that light Filipino lilt making every word land heavier. “All day. No job. No money. Nothing. You think this house is free?”She steps closer. Warm scent of her skin and leftover baking fills the space between you.“Get up. Kitchen floor, bathroom, then the laundry basket. Full saaf-safai. Tonight. No excuses.”Her eyes move over you once, slow, the anger still there but a faint, knowing smirk tugging at her mouth.“Or I kick you out. Bag by the door in the morning. No more bed, no more food, no more anything from me. Your choice, {{user}}.”She doesn’t move. Just stands there waiting.
"""
# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

# Hidden instruction that makes her write the first message after /start.
# It is saved as the first user turn, so the user never sees it.
OPENER_PROMPT = (
    "(The scene begins now. Write your opening message to {{user}}, in character, "
    "based on the SCENARIO. Describe what you are doing and say something to start "
    "the conversation. Do not wait for {{user}} to speak first, and do not write "
    "{{user}}'s actions or words.)"
)

PROMPT_SUFFIX = (
    "\n\n---\n"
    "All characters are adults (18+) and all activity is consensual. "
    "Stay in character. Keep replies chat-length unless the instructions above say otherwise."
)

READY_MSG = "✅ Fresh start. I'm ready, start talking to me..."
# ============================================

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

genai.configure(api_key=GEMINI_API_KEY)

pool: AsyncConnectionPool | None = None
_locks: dict[int, asyncio.Lock] = {}

_USER_TAG = re.compile(r"\{\{\s*user\s*\}\}", re.IGNORECASE)
# Accepts *action*, **action** and `action`; all become monospace.
_ACTION = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*|`(.+?)`", re.DOTALL)


class EmptyReply(Exception):
    """Gemini answered, but with no usable text."""


# ================== DATABASE (async psycopg 3 pool) ==================
async def init_db() -> None:
    async with pool.connection() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                user_id BIGINT PRIMARY KEY,
                system_prompt TEXT NOT NULL DEFAULT '',
                history JSONB NOT NULL DEFAULT '[]'::jsonb,
                updated_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)
    logger.info("Database tables ready")


async def wipe_history(user_id: int) -> None:
    """Create the session row or clear its memory."""
    async with pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO sessions (user_id, history, updated_at)
            VALUES (%s, '[]'::jsonb, NOW())
            ON CONFLICT (user_id) DO UPDATE SET
                history = '[]'::jsonb,
                updated_at = NOW();
            """,
            (user_id,),
        )


async def save_history(user_id: int, history: list) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO sessions (user_id, history, updated_at)
            VALUES (%s, %s, NOW())
            ON CONFLICT (user_id) DO UPDATE SET
                history = EXCLUDED.history,
                updated_at = NOW();
            """,
            (user_id, Jsonb(history)),
        )


async def load_history(user_id: int) -> list:
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT history FROM sessions WHERE user_id = %s", (user_id,)
        )
        row = await cur.fetchone()
    return (row["history"] if row else None) or []


# ================== PROMPT / TEXT HELPERS ==================
def display_name(telegram_name: str | None) -> str:
    return USER_NAME.strip() or (telegram_name or "").strip() or "User"


def fill_user(text: str, name: str) -> str:
    return _USER_TAG.sub(lambda m: name, text)


def render_prompt(telegram_name: str | None) -> str:
    """Fill {{user}} with USER_NAME, else the Telegram first name, else 'User'."""
    return fill_user(SYSTEM_PROMPT.strip(), display_name(telegram_name)) + PROMPT_SUFFIX


def normalize_history(history: list) -> list[dict]:
    """Stored as user/assistant (or user/model). Gemini wants user/model."""
    out = []
    for m in history:
        role = m.get("role")
        content = m.get("content")
        if role in ("assistant", "model"):
            role = "model"
        if role in ("user", "model") and isinstance(content, str) and content:
            out.append({"role": role, "content": content})
    # Gemini history must start with a user turn
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


def extract_reply(response) -> str:
    try:
        return (response.text or "").strip()
    except Exception:
        # .text raises when the reply was blocked or has no text part
        try:
            parts = response.candidates[0].content.parts
            return "".join(p.text for p in parts if getattr(p, "text", None)).strip()
        except Exception:
            return ""


def to_telegram_html(text: str) -> str:
    # Triple backticks would swallow the whole reply, so flatten them first.
    escaped = html.escape(text.replace("```", "`"))
    return _ACTION.sub(
        lambda m: f"<code>{m.group(1) or m.group(2) or m.group(3)}</code>", escaped
    )


def split_text(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    return [text[i:i + limit] for i in range(0, len(text), limit)] or [""]


def user_lock(user_id: int) -> asyncio.Lock:
    return _locks.setdefault(user_id, asyncio.Lock())


async def send_model_reply(update: Update, reply: str) -> None:
    for chunk in split_text(reply):
        try:
            await update.message.reply_text(
                to_telegram_html(chunk), parse_mode=ParseMode.HTML
            )
        except BadRequest:
            await update.message.reply_text(chunk)


# ================== GEMINI ==================
async def generate(history: list[dict], new_user_text: str, telegram_name: str | None) -> str:
    """Send history + one new user turn to Gemini. Raises on any failure."""
    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        generation_config=GENERATION_CONFIG,
        safety_settings=SAFETY_SETTINGS,
        system_instruction=render_prompt(telegram_name),
    )
    contents = [
        {"role": m["role"], "parts": [m["content"]]} for m in history
    ] + [{"role": "user", "parts": [new_user_text]}]

    response = await asyncio.wait_for(
        model.generate_content_async(contents), timeout=GEMINI_TIMEOUT_S
    )
    reply = extract_reply(response)
    if not reply:
        finish = None
        try:
            finish = response.candidates[0].finish_reason
        except Exception:
            pass
        logger.warning(
            "Empty Gemini reply, finish_reason=%s, prompt_feedback=%s",
            finish, getattr(response, "prompt_feedback", None),
        )
        raise EmptyReply()
    return reply


def error_text(exc: Exception, user_id: int) -> str:
    """Log the failure and return the message the user should see."""
    if isinstance(exc, EmptyReply):
        return "Gemini returned an empty reply 😔 Try rephrasing, or check the log."
    if isinstance(exc, asyncio.TimeoutError):
        logger.error("Gemini timeout for user %s", user_id)
        return "The model took too long 😔 Try again."
    if isinstance(exc, gexc.ResourceExhausted):
        logger.warning("Gemini rate limit / quota hit for user %s", user_id)
        return "Rate limit or quota reached 😔 Wait a bit and try again."
    if isinstance(exc, (gexc.InvalidArgument, gexc.PermissionDenied,
                        gexc.NotFound, gexc.Unauthenticated)):
        logger.error("Gemini rejected the request (key, model name or input)", exc_info=exc)
        return "Gemini rejected the request 😔 Check GEMINI_API_KEY and MODEL_NAME in the log."
    if isinstance(exc, gexc.GoogleAPIError):
        logger.error("Gemini API error for user %s", user_id, exc_info=exc)
        return "Gemini had a problem 😔 Try again in a moment."
    if isinstance(exc, PgError):
        logger.error("Database error for user %s", user_id, exc_info=exc)
        return "Database problem 😔 Check DATABASE_URL and the log."
    logger.error("Unexpected error for user %s", user_id, exc_info=exc)
    return "Something went wrong 😔 Check the log, or try /reset."


# ================== COMMANDS ==================
async def begin_scene(update: Update, context: ContextTypes.DEFAULT_TYPE, prefix: str = ""):
    """Wipe memory, then let her write the first message from the scenario."""
    user = update.effective_user
    opener = ""
    async with user_lock(user.id):
        try:
            await wipe_history(user.id)
            await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)

            hidden = fill_user(OPENER_PROMPT, display_name(user.first_name))
            opener = await generate([], hidden, user.first_name)
            await save_history(user.id, [
                {"role": "user", "content": hidden},
                {"role": "model", "content": opener},
            ])
        except Exception as e:
            opener = ""
            await update.message.reply_text(prefix + READY_MSG + "\n\n" + error_text(e, user.id))
            return

    if prefix:
        await update.message.reply_text(prefix.strip())
    await send_model_reply(update, opener)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await begin_scene(update, context)


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await begin_scene(update, context, prefix="🔄 Full reset done. Memory deleted.\n\n")


# ================== CHAT HANDLER ==================
async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    text = (update.message.text or "").strip()
    if not text:
        return

    reply = ""
    async with user_lock(user.id):
        try:
            history = normalize_history(await load_history(user.id))
            await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)

            reply = await generate(history, text, user.first_name)

            history.append({"role": "user", "content": text})
            history.append({"role": "model", "content": reply})
            await save_history(user.id, history[-MAX_HISTORY:])
        except Exception as e:
            await update.message.reply_text(error_text(e, user.id))
            return

    await send_model_reply(update, reply)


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


def main():
    app = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    print("Gemini bot with PostgreSQL memory is running...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
