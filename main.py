import os
import logging
import re
from enum import Enum, auto
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ConversationHandler,
    filters,
    ContextTypes,
)
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold

# ================== CONFIG ==================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.1-flash-lite"
# ============================================

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

genai.configure(api_key=GEMINI_API_KEY)

generation_config = {
    "temperature": 1.05,
    "top_p": 0.92,
    "top_k": 40,
    "max_output_tokens": 320,
}

SAFETY_SETTINGS = {
    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
}

class State(Enum):
    SETTING_PERSONA = auto()
    SETTING_AI_NAME = auto()
    SETTING_USERNAME = auto()
    ACTIVE = auto()

user_setup = {}
user_chats = {}


def clean_markdown(text: str) -> str:
    """Telegram Markdown ke liye safe banata hai"""
    if not text:
        return text
    # Sirf basic clean
    text = text.replace("```", "`")
    return text.strip()


def build_system_prompt(data: dict) -> str:
    scenario = data.get('scenario', 'Koi specific scenario set nahi hai. Natural ghar wale mahaul mein baat shuru karo.')
    
    return f"""
You are roleplaying as: {data.get('ai_name', 'AI')}

PERSONA:
{data.get('persona', '')}

User's name: {data.get('username', 'User')}

Current Scenario:
{scenario}

Very Important Rules:
1. Har reply maximum 110-120 words ka hi hona chahiye. Kabhi bhi isse zyada mat likhna.
2. Reply hamesha complete hona chahiye. Beech mein cut mat karna.
3. Direct sexual ya seductive mat ban. Pehle apne character (stepmother) ke according behave karo.
4. Normal baat, halki teasing, care, ghar wala mahaul, scenario build karo. Tension dheere dheere badhao.
5. Chat ek continuous story ki tarah chale.
6. Actions ke liye single backticks use karo: `she smiles softly`
7. Jo baat bolti hai usko **bold** mein likho: **Aaja beta, yahan baith.**
8. Emojis natural use karo.
9. Agar user Hinglish mein baat kare to Hinglish mein jawab do.

Stay fully in character. Never break character.
"""


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_setup[user_id] = {
        "persona": "",
        "ai_name": "",
        "username": "",
        "scenario": ""
    }
    user_chats.pop(user_id, None)

    await update.message.reply_text(
        "🔥 **Setup started**\n\n"
        "**STEP 1: PERSONA**\n"
        "Apne character ki personality describe karo.\n\n"
        "Jab ho jaye to → /done",
        parse_mode="Markdown"
    )
    return State.SETTING_PERSONA.value


async def persona_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    text = update.message.text.strip()

    if text.lower() in ("/done", "done"):
        data = user_setup.get(user_id, {})
        if not data.get("persona") or not data["persona"].strip():
            await update.message.reply_text("Pehle persona likho, phir /done karo.")
            return State.SETTING_PERSONA.value

        await update.message.reply_text(
            "✅ Persona save ho gaya.\n\n"
            "**STEP 2: AI NAME**\n"
            "Mera naam kya rakhna hai?\n\nType name then /done",
            parse_mode="Markdown"
        )
        return State.SETTING_AI_NAME.value

    if user_id not in user_setup:
        user_setup[user_id] = {"persona": "", "ai_name": "", "username": "", "scenario": ""}
    current = user_setup[user_id].get("persona", "")
    user_setup[user_id]["persona"] = (current + "\n" + text).strip() if current else text

    await update.message.reply_text("✅ Mil gaya. Aur details bhejo ya /done karo.")
    return State.SETTING_PERSONA.value


async def ai_name_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    text = update.message.text.strip()

    if text.lower() in ("/done", "done"):
        if not user_setup.get(user_id, {}).get("ai_name"):
            await update.message.reply_text("Pehle naam likho, phir /done.")
            return State.SETTING_AI_NAME.value

        await update.message.reply_text(
            "✅ Naam save ho gaya.\n\n"
            "**STEP 3: YOUR NAME**\n"
            "Tera naam kya hai?\n\nType name then /done",
            parse_mode="Markdown"
        )
        return State.SETTING_USERNAME.value

    if user_id not in user_setup:
        user_setup[user_id] = {"persona": "", "ai_name": "", "username": "", "scenario": ""}
    user_setup[user_id]["ai_name"] = text
    await update.message.reply_text(f"Naam save: **{text}**\nAb /done karo.", parse_mode="Markdown")
    return State.SETTING_AI_NAME.value


async def username_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    text = update.message.text.strip()

    if text.lower() in ("/done", "done"):
        data = user_setup.get(user_id, {})
        if not data.get("username"):
            await update.message.reply_text("Pehle apna naam likho, phir /done.")
            return State.SETTING_USERNAME.value

        system_prompt = build_system_prompt(data)
        model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            generation_config=generation_config,
            safety_settings=SAFETY_SETTINGS,
            system_instruction=system_prompt
        )
        user_chats[user_id] = model.start_chat(history=[])

        intro = (
            f"🔥 **Scene Ready**\n\n"
            f"**Character:** {data.get('ai_name')}\n"
            f"**Tera naam:** {data.get('username')}\n\n"
            f"Ab baat shuru kar.\n\n"
            f"Scenario set karne ke liye → /scenario"
        )
        await update.message.reply_text(intro, parse_mode="Markdown")
        return State.ACTIVE.value

    if user_id not in user_setup:
        user_setup[user_id] = {"persona": "", "ai_name": "", "username": "", "scenario": ""}
    user_setup[user_id]["username"] = text
    await update.message.reply_text(f"Naam save: **{text}**\nAb /done karo.", parse_mode="Markdown")
    return State.SETTING_USERNAME.value


async def scenario_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    text = update.message.text.strip()

    if text.lower() in ["/scenario", "scenario"]:
        await update.message.reply_text(
            "Scenario set karne ke liye aise likho:\n\n"
            "`/scenario Raat ke 11:30, ghar mein sirf hum dono hain...`"
        )
        return State.ACTIVE.value

    scenario_text = text[9:].strip() if text.lower().startswith("/scenario") else text

    if user_id not in user_setup:
        user_setup[user_id] = {"persona": "", "ai_name": "", "username": "", "scenario": ""}

    user_setup[user_id]["scenario"] = scenario_text
    data = user_setup[user_id]
    system_prompt = build_system_prompt(data)

    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        generation_config=generation_config,
        safety_settings=SAFETY_SETTINGS,
        system_instruction=system_prompt
    )

    # History ko limit karke rakhte hain
    old_history = []
    if user_id in user_chats:
        try:
            old_history = user_chats[user_id].history[-12:]  # last 12 messages only
        except:
            pass

    user_chats[user_id] = model.start_chat(history=old_history)

    await update.message.reply_text(
        f"✅ **Scenario set ho gaya**\n\n`{scenario_text}`",
        parse_mode="Markdown"
    )
    return State.ACTIVE.value


async def active_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_message = update.message.text

    if user_id not in user_chats:
        await update.message.reply_text("Session lost. /start ya /reset karo.")
        return ConversationHandler.END

    try:
        # Pehle streaming try karte hain
        response = user_chats[user_id].send_message(user_message, stream=True)

        msg = await update.message.reply_text("...")
        full_reply = ""

        for chunk in response:
            if chunk.text:
                full_reply += chunk.text
                if len(full_reply) % 35 < 12:
                    try:
                        await msg.edit_text(full_reply + " ▌", parse_mode="Markdown")
                    except:
                        pass

        cleaned = clean_markdown(full_reply)
        await msg.edit_text(cleaned, parse_mode="Markdown")

    except Exception as e:
        error_text = str(e)
        logger.error(f"Error: {error_text}")

        # User ko dikhate hain kya error aaya (temporary)
        await update.message.reply_text(
            f"⚠️ Thoda issue aaya...\n`{error_text[:180]}`\n\nDobara try kar rahi hoon...",
            parse_mode="Markdown"
        )

        # Non-streaming fallback
        try:
            response = user_chats[user_id].send_message(user_message)
            reply = clean_markdown(response.text)
            await update.message.reply_text(reply, parse_mode="Markdown")
        except Exception as e2:
            # Last recovery
            data = user_setup.get(user_id, {})
            system_prompt = build_system_prompt(data)

            model = genai.GenerativeModel(
                model_name=MODEL_NAME,
                generation_config=generation_config,
                safety_settings=SAFETY_SETTINGS,
                system_instruction=system_prompt
            )
            user_chats[user_id] = model.start_chat(history=[])

            try:
                recovery = user_chats[user_id].send_message(
                    f"(Scene continue karo. Last message: {user_message})"
                )
                await update.message.reply_text(clean_markdown(recovery.text), parse_mode="Markdown")
            except Exception:
                await update.message.reply_text(
                    "Main wapas aa gayi, lekin thoda issue ho raha hai.\n"
                    "Thoda soft message bhej ke try kar, ya /reset kar le."
                )

    return State.ACTIVE.value


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_setup.pop(user_id, None)
    user_chats.pop(user_id, None)

    await update.message.reply_text(
        "🔄 **Full reset ho gaya.**\nSaari memory delete.\n\nPhir se setup...",
        parse_mode="Markdown"
    )
    return await start(update, context)


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_setup.pop(user_id, None)
    user_chats.pop(user_id, None)
    await update.message.reply_text("Cancel ho gaya. /start se shuru karo.")
    return ConversationHandler.END


def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()

    conv_handler = ConversationHandler(
        entry_points=[
            CommandHandler("start", start),
            CommandHandler("reset", reset),
        ],
        states={
            State.SETTING_PERSONA.value: [MessageHandler(filters.TEXT, persona_handler)],
            State.SETTING_AI_NAME.value: [MessageHandler(filters.TEXT, ai_name_handler)],
            State.SETTING_USERNAME.value: [MessageHandler(filters.TEXT, username_handler)],
            State.ACTIVE.value: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, active_handler),
                CommandHandler("scenario", scenario_handler),
                CommandHandler("reset", reset),
            ],
        },
        fallbacks=[
            CommandHandler("cancel", cancel),
            CommandHandler("reset", reset),
            CommandHandler("scenario", scenario_handler),
        ],
        allow_reentry=True,
    )

    app.add_handler(conv_handler)
    print("Bot running with better error handling...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
