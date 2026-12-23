import pandas as pd
from sqlalchemy import text
from backend.database import engine


def load_deliveries():

    query = text("""
        SELECT DISTINCT ON (d.order_id)
            d.id,
            d.order_id,
            d.gps_mismatch_m,
            d.dwell_time_sec,
            d.otp_verified,
            d.gps_accuracy_m,
            d.created_at,
            r.risk_score,
            r.risk_level,
            r.recommended_action,
            v.customer_response,
            COALESCE(
                v.status,
                p.status,
                'NOT_VERIFIED'
            ) AS status,
            v.final_action
        FROM deliveries d
        JOIN risk_predictions r
            ON d.id = r.delivery_id
        LEFT JOIN verifications v
            ON r.id = v.prediction_id
        LEFT JOIN pending_verifications p
            ON d.order_id = p.order_id
        ORDER BY d.order_id, d.id DESC,
                 r.id DESC, v.id DESC
    """)

    with engine.connect() as connection:

        df = pd.read_sql(query, connection)

    return df