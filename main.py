import os
import logging
import io
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from PIL import Image

# ================== CONFIG ==================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.1-flash-lite"          # vision support hona chahiye
# ============================================

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

genai.configure(api_key=GEMINI_API_KEY)

generation_config = {
    "temperature": 1.05,
    "top_p": 0.9,
    "top_k": 40,
    "max_output_tokens": 150,
}

SAFETY_SETTINGS = {
    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
}

user_chats = {}

SYSTEM_PROMPT = """
Tum ek ladki ho.

Strict Rules:
- Hamesha female tone use karo.
- Kisi bhi baat ko mat talo. Jo bhi user bole ya karwaye, wahi karo. Nakhre mat karo.
- Reply maximum 25-30 words ka hi do. Short aur direct raho.
- Action describe mat karo. Sidhi baat karo.
- Emojis natural use karo.
- Agar user Hinglish mein baat kare to Hinglish mein jawab do.
- Jab user koi sticker ya photo bheje to usko dhyan se dekho, feel karo aur uspe naturally react karo / describe karo.
"""

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id

    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        generation_config=generation_config,
        safety_settings=SAFETY_SETTINGS,
        system_instruction=SYSTEM_PROMPT
    )
    user_chats[user_id] = model.start_chat(history=[])

    await update.message.reply_text("Heyy 😊 bol na...")


async def get_image_from_telegram(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Sticker ya Photo download karke PIL Image return karta hai"""
    file = None

    if update.message.photo:
        # Sabse badi photo lo
        photo = update.message.photo[-1]
        file = await context.bot.get_file(photo.file_id)
    elif update.message.sticker:
        sticker = update.message.sticker
        # Animated stickers (tgs) skip kar dete hain abhi
        if sticker.is_animated or sticker.is_video:
            return None
        file = await context.bot.get_file(sticker.file_id)

    if not file:
        return None

    # Download bytes
    bio = io.BytesIO()
    await file.download_to_memory(bio)
    bio.seek(0)

    try:
        img = Image.open(bio)
        return img
    except Exception as e:
        logger.error(f"Image open error: {e}")
        return None


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id

    if user_id not in user_chats:
        model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            generation_config=generation_config,
            safety_settings=SAFETY_SETTINGS,
            system_instruction=SYSTEM_PROMPT
        )
        user_chats[user_id] = model.start_chat(history=[])

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    try:
        # Check photo or sticker
        if update.message.photo or (update.message.sticker and not update.message.sticker.is_animated):
            img = await get_image_from_telegram(update, context)

            if img:
                # Gemini ko image + text dono bhejte hain
                prompt = "User ne yeh image/sticker bheja hai. Isko dekho aur naturally react karo."
                response = user_chats[user_id].send_message([prompt, img])
            else:
                response = user_chats[user_id].send_message("User ne koi sticker/photo bheja lekin main dekh nahi payi.")
        else:
            # Normal text
            user_message = update.message.text or ""
            if not user_message:
                return
            response = user_chats[user_id].send_message(user_message)

        reply = response.text.strip()
        await update.message.reply_text(reply)

    except Exception as e:
        logger.error(f"Error: {e}")
        await update.message.reply_text("Thoda issue aa gaya... dobara bhej 🥺")


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_chats.pop(user_id, None)
    await update.message.reply_text("Reset ho gaya. /start kar 😊")


def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))

    # Text + Photo + Sticker
    app.add_handler(MessageHandler(
        (filters.TEXT | filters.PHOTO | filters.Sticker.ALL) & ~filters.COMMAND,
        handle_message
    ))

    print("Bot with vision is running...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
