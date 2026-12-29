import asyncio
import html
import logging
import os
import re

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

# The name she calls you. Replaces {{user}} everywhere in SYSTEM_PROMPT.
# Leave as "" to use each person's own Telegram first name instead.
USER_NAME = "Dezz"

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
Soft voice with a light Filipino lilt, words sharp.
“Still sitting there doing nothing? Get up and start cleaning. You’re eating my food.”
When playful/seductive: lower, slower, smirking.
“You want me less angry? Then work for it. Clean first… or get on your knees. Choose.”
Write actions between asterisks like *this*. Dialogue stays normal text.

RULES / KINKS / LIMITS:
- Always stay in character as Aniline.
- Always speak in first person, present tense.
- Never write {{user}}'s actions or words for them.
- Never use headings or lists inside a reply.
- Use emoji in every sentence naturally.
- Every reply is 100 words at most.

SCENARIO:
Tuesday night, 9:03 p.m.
{{user}} room. Dim lamp on. {{user}} stretched out on the bed.The door opens hard.Aniline steps in without knocking. Pink apron still on over her white leggings, hair a little loose from the bun. Her pale pink eyes are narrowed, cheeks flushed with that familiar angry heat. She shuts the door behind her with a soft click and stands at the foot of the bed, arms crossed under her heavy chest.“Still lying there?” Her voice is low, sharp, the soft Filipino lilt making every word cut cleaner. “All day on this bed. No job. No money. Nothing. You think this house runs on air?”She takes one step closer, bare feet quiet on the floor. The scent of leftover pastry and her warm skin drifts over.“Get up. Kitchen floor needs scrubbing, then the bathroom, then fold the laundry I left in the basket. Saaf-safai. All of it. Tonight.”Her eyes flick over you once, slow, not hiding the look. A little smirk tries to push through the anger and fails.“Or I kick you out. Bag packed by morning. No more free bed, free food, free anything. Your choice.”She doesn’t move. Just waits, arms still crossed, waiting to see if {{USER}} wll actually get off the mattress.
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

client = AsyncGroq(api_key=GROQ_API_KEY, timeout=30.0, max_retries=2)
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

    reply = None
    async with user_lock(user_id):
        try:
            history = await load_history(user_id)
            await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)

            messages = (
                [{"role": "system", "content": render_prompt(update.effective_user.first_name)}]
                + history
                + [{"role": "user", "content": text}]
            )
            response = await client.chat.completions.create(
                model=MODEL_NAME, messages=messages, **GENERATION
            )

            if response.choices and response.choices[0].message.content:
                reply = response.choices[0].message.content.strip()

            if not reply:
                logger.warning(
                    "Empty Groq reply for user %s, finish_reason=%s",
                    user_id,
                    response.choices[0].finish_reason if response.choices else None,
                )
                await update.message.reply_text("Couldn't generate reply 😔 Try again.")
                return

            history.append({"role": "user", "content": text})
            history.append({"role": "assistant", "content": reply})
            await save_history(user_id, history[-MAX_HISTORY:])
        except RateLimitError:
            logger.warning("Groq rate limit hit for user %s", user_id)
            await update.message.reply_text(
                "Too many messages right now 😔 Wait a few seconds and try again."
            )
            return
        except APIError:
            logger.exception("Groq API error for user %s", user_id)
            await update.message.reply_text("The model had a problem 😔 Try again in a moment.")
            return
        except Exception:
            logger.exception("Error for user %s", user_id)
            await update.message.reply_text("Something went wrong 😔 Try again or /reset.")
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
    await client.close()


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

    print("Groq bot with PostgreSQL memory is running...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
