import json

from sqlalchemy import text
from backend.database import engine


def save_pending(evidence, chat_id):

    with engine.begin() as connection:

        result = connection.execute(
            text("""
                INSERT INTO pending_verifications
                (order_id, evidence, chat_id, status)
                VALUES (
                    :order_id,
                    CAST(:evidence AS JSONB),
                    :chat_id,
                    'PENDING'
                )
                ON CONFLICT (order_id) DO NOTHING
            """),
            {
                "order_id": evidence["order_id"],
                "evidence": json.dumps(evidence),
                "chat_id": int(chat_id)
            }
        )

        return result.rowcount == 1


def get_pending(order_id, chat_id):

    with engine.connect() as connection:

        return connection.execute(
            text("""
                SELECT evidence
                FROM pending_verifications
                WHERE order_id = :order_id
                AND chat_id = :chat_id
                AND status = 'PENDING'
            """),
            {
                "order_id": order_id,
                "chat_id": int(chat_id)
            }
        ).scalar_one_or_none()


def claim_pending(order_id, chat_id):

    with engine.begin() as connection:

        return connection.execute(
            text("""
                UPDATE pending_verifications
                SET status = 'PROCESSING'
                WHERE order_id = :order_id
                AND chat_id = :chat_id
                AND status = 'PENDING'
                RETURNING evidence
            """),
            {
                "order_id": order_id,
                "chat_id": int(chat_id)
            }
        ).scalar_one_or_none()


def update_status(order_id, chat_id, status):

    with engine.begin() as connection:

        connection.execute(
            text("""
                UPDATE pending_verifications
                SET status = :status
                WHERE order_id = :order_id
                AND chat_id = :chat_id
            """),
            {
                "order_id": order_id,
                "chat_id": int(chat_id),
                "status": status
            }
        )