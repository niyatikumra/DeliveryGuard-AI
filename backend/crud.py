from sqlalchemy.orm import Session

from backend.database import engine
from backend.models import (
    Delivery,
    RiskPrediction,
    Verification
)


def save_verification(evidence, prediction, verification=None):

    with Session(engine) as session:
        with session.begin():

            delivery = Delivery(
                order_id=evidence["order_id"],
                gps_mismatch_m=evidence["gps_mismatch_m"],
                dwell_time_sec=evidence["dwell_time_sec"],
                otp_verified=evidence["otp_verified"],
                gps_accuracy_m=evidence["gps_accuracy_m"]
            )

            session.add(delivery)
            session.flush()

            risk = RiskPrediction(
                delivery_id=delivery.id,
                risk_score=prediction["risk_score"],
                risk_level=prediction["risk_level"],
                recommended_action=prediction[
                    "recommended_action"
                ]
            )

            session.add(risk)
            session.flush()

            if verification is not None:

                record = Verification(
                    prediction_id=risk.id,
                    customer_response=verification.get(
                        "customer_response"
                    ),
                    status=verification.get("status"),
                    final_action=verification.get(
                        "final_action"
                    ),
                    reason=verification.get("reason"),
                    automatic_penalty=False,
                    automatic_refund=False
                )

                session.add(record)

            delivery_id = delivery.id

        return delivery_id