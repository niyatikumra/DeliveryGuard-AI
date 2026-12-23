import os
import uuid
import asyncio

from pathlib import Path
from dotenv import load_dotenv

import httpx

from integrations.notification import (
    send_verification_notification
)

from integrations.pending_store import (
    save_pending,
    update_status
)


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

API_URL = "http://127.0.0.1:8000"


async def process_delivery():

    if not CHAT_ID:
        raise ValueError("Telegram Chat ID missing")

    evidence = {
        "order_id": "DG_AUTO_" + uuid.uuid4().hex[:8],
        "gps_mismatch_m": 350,
        "dwell_time_sec": 15,
        "otp_verified": 0,
        "gps_accuracy_m": 10
    }

    async with httpx.AsyncClient(timeout=15) as client:

        response = await client.post(
            f"{API_URL}/predict",
            json=evidence
        )

        response.raise_for_status()

        prediction = response.json()

    print("Order ID:", evidence["order_id"])
    print("Risk score:", prediction["risk_score"])
    print("Risk level:", prediction["risk_level"])

    if prediction["risk_level"] != "High":

        print("Telegram verification not required.")
        return

    created = save_pending(evidence, CHAT_ID)

    if not created:
        print("Verification already exists.")
        return

    try:

        await send_verification_notification(
            evidence["order_id"]
        )

    except Exception:

        update_status(
            evidence["order_id"],
            CHAT_ID,
            "NOTIFICATION_UNCERTAIN"
        )

        print("Notification delivery could not be confirmed.")
        return

    print("Telegram notification sent successfully!")
    print("Awaiting customer response...")


if __name__ == "__main__":
    asyncio.run(process_delivery())