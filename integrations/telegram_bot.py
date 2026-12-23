import os
from pathlib import Path

import httpx

from dotenv import load_dotenv

from telegram import Update

from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes
)

from integrations.pending_store import (
    claim_pending,
    update_status
)


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

API_URL = "http://127.0.0.1:8000"


def authorized(update):

    return (
        update.effective_chat is not None
        and update.effective_chat.type == "private"
        and str(update.effective_chat.id) == CHAT_ID
    )


async def start(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    if not authorized(update):
        return

    await update.message.reply_text(
        "Welcome to DeliveryGuard AI!\n\n"
        "Automatic Delivery Verification System\n\n"
        "You will receive simulated delivery "
        "verification notifications here.\n\n"
        "No real orders or payments are processed."
    )


async def handle_response(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    query = update.callback_query

    if not authorized(update):
        await query.answer("Unauthorized request")
        return

    await query.answer()

    response, order_id = query.data.split(":", 1)

    chat_id = update.effective_chat.id

    evidence = claim_pending(order_id, chat_id)

    if evidence is None:

        await query.answer(
            "Verification already processed or unavailable.",
            show_alert=True
        )

        return

    payload = {
        **evidence,
        "customer_response": response
    }

    try:

        async with httpx.AsyncClient(
            timeout=15
        ) as client:

            result = await client.post(
                f"{API_URL}/verify",
                json=payload
            )

            result.raise_for_status()

            data = result.json()

    except (httpx.HTTPError, ValueError):

        update_status(
            order_id,
            chat_id,
            "REVIEW_REQUIRED"
        )

        await query.edit_message_text(
            "Verification could not be confirmed.\n"
            "Manual review is required."
        )

        return

    verification = data["verification"]

    update_status(
        order_id,
        chat_id,
        verification["status"]
    )

    await query.edit_message_text(
        "DeliveryGuard AI - Verification Result\n\n"
        f"Order ID: {order_id}\n"
        f"Customer response: {response}\n"
        f"Status: {verification['status']}\n"
        f"Final action: {verification['final_action']}\n"
        f"Database ID: {data['database_id']}\n\n"
        "Response saved successfully.\n"
        "No automatic penalty or refund."
    )


def main():

    if not TOKEN or not CHAT_ID:
        raise ValueError("Telegram configuration missing")

    app = Application.builder().token(TOKEN).build()

    app.add_handler(
        CommandHandler("start", start)
    )

    app.add_handler(
        CallbackQueryHandler(
            handle_response,
            pattern=r"^(yes|no):DG_AUTO_[a-f0-9]{8}$"
        )
    )

    print("DeliveryGuard AI Automatic Bot is running!")

    app.run_polling()


if __name__ == "__main__":
    main()