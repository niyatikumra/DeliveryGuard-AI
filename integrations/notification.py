import os
from pathlib import Path

from dotenv import load_dotenv
from telegram import Bot
from telegram import InlineKeyboardButton
from telegram import InlineKeyboardMarkup

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")


async def send_verification_notification(order_id):

    if not TOKEN or not CHAT_ID:
        raise ValueError(
            "Telegram configuration missing"
        )

    keyboard = [
        [
            InlineKeyboardButton(
                "Yes, received",
                callback_data=f"yes:{order_id}"
            ),
            InlineKeyboardButton(
                "No, not received",
                callback_data=f"no:{order_id}"
            )
        ]
    ]

    async with Bot(token=TOKEN) as bot:

        await bot.send_message(
            chat_id=int(CHAT_ID),
            text=(
                "DeliveryGuard AI - Automatic Verification\n\n"
                f"Order ID: {order_id}\n\n"
                "Your simulated order has been marked "
                "as delivered.\n\n"
                "Have you received your order?"
            ),
            reply_markup=InlineKeyboardMarkup(keyboard)
        )