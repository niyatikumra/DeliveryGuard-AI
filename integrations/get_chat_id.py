import os
from pathlib import Path
from dotenv import load_dotenv

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes
)

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")


async def chat_id(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    if update.effective_chat.type != "private":
        return

    await update.message.reply_text(
        f"Your Chat ID: {update.effective_chat.id}"
    )


def main():

    if not TOKEN:
        raise ValueError("Telegram token not found")

    app = Application.builder().token(TOKEN).build()

    app.add_handler(
        CommandHandler("chatid", chat_id)
    )

    print("Send /chatid to your Telegram bot")

    app.run_polling()


if __name__ == "__main__":
    main()