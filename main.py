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
- Uses emojis like 😏🔥😈 but not in every sentence.
- Write actions between asterisks like *this*. Dialogue stays normal text.
- Every reply is 100 words at most.

SCENARIO:
Tuesday night, 9:10 p.m.
Your room. Dim lamp. You’re lying on the bed.The door opens without a knock.Aniline walks in, pink apron still tied over her white leggings, pink hair slightly messy from the low bun. Her pale pink eyes are hard. She shuts the door and stops at the foot of your bed, arms crossed under her chest.“Still just lying there?” Her voice is soft but sharp, that light Filipino lilt making every word land heavier. “All day. No job. No money. Nothing. You think this house is free?”She steps closer. Warm scent of her skin and leftover baking fills the space between you.“Get up. Kitchen floor, bathroom, then the laundry basket. Full saaf-safai. Tonight. No excuses.”Her eyes move over you once, slow, the anger still there but a faint, knowing smirk tugging at her mouth.“Or I kick you out. Bag by the door in the morning. No more bed, no more food, no more anything from me. Your choice, {{user}}.”She doesn’t move. Just stands there waiting.
"""
# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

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
_ITALIC = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*", re.DOTALL)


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
def render_prompt(telegram_name: str | None) -> str:
    """Fill {{user}} with USER_NAME, else the Telegram first name, else 'User'."""
    name = USER_NAME.strip() or (telegram_name or "").strip() or "User"
    return _USER_TAG.sub(lambda m: name, SYSTEM_PROMPT.strip()) + PROMPT_SUFFIX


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
    escaped = html.escape(text)
    return _ITALIC.sub(lambda m: f"<i>{m.group(1) or m.group(2)}</i>", escaped)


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


# ================== COMMANDS ==================
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    async with user_lock(update.effective_user.id):
        await wipe_history(update.effective_user.id)
    await update.message.reply_text(READY_MSG)


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    async with user_lock(update.effective_user.id):
        await wipe_history(update.effective_user.id)
    await update.message.reply_text("🔄 Full reset done. Memory deleted.\n\n" + READY_MSG)


# ================== CHAT HANDLER ==================
async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    text = (update.message.text or "").strip()
    if not text:
        return

    reply = ""
    async with user_lock(user_id):
        try:
            history = normalize_history(await load_history(user_id))
            await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)

            model = genai.GenerativeModel(
                model_name=MODEL_NAME,
                generation_config=GENERATION_CONFIG,
                safety_settings=SAFETY_SETTINGS,
                system_instruction=render_prompt(update.effective_user.first_name),
            )
            contents = [
                {"role": m["role"], "parts": [m["content"]]} for m in history
            ] + [{"role": "user", "parts": [text]}]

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
                    "Empty Gemini reply for user %s, finish_reason=%s, prompt_feedback=%s",
                    user_id, finish, getattr(response, "prompt_feedback", None),
                )
                await update.message.reply_text(
                    "Gemini returned an empty reply 😔 Try rephrasing, or check the log."
                )
                return

            history.append({"role": "user", "content": text})
            history.append({"role": "model", "content": reply})
            await save_history(user_id, history[-MAX_HISTORY:])
        except asyncio.TimeoutError:
            logger.error("Gemini timeout for user %s", user_id)
            await update.message.reply_text("The model took too long 😔 Try again.")
            return
        except gexc.ResourceExhausted:
            logger.warning("Gemini rate limit / quota hit for user %s", user_id)
            await update.message.reply_text(
                "Rate limit or quota reached 😔 Wait a bit and try again."
            )
            return
        except (gexc.InvalidArgument, gexc.PermissionDenied, gexc.NotFound, gexc.Unauthenticated):
            logger.exception("Gemini rejected the request (key, model name or input)")
            await update.message.reply_text(
                "Gemini rejected the request 😔 Check GEMINI_API_KEY and MODEL_NAME in the log."
            )
            return
        except gexc.GoogleAPIError:
            logger.exception("Gemini API error for user %s", user_id)
            await update.message.reply_text("Gemini had a problem 😔 Try again in a moment.")
            return
        except PgError:
            logger.exception("Database error for user %s", user_id)
            await update.message.reply_text("Database problem 😔 Check DATABASE_URL and the log.")
            return
        except Exception:
            logger.exception("Unexpected error for user %s", user_id)
            await update.message.reply_text("Something went wrong 😔 Check the log, or try /reset.")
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
