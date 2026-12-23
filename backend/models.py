from sqlalchemy import (
    Column, Integer, String, Float,
    Boolean, DateTime, Text, ForeignKey
)
from sqlalchemy.orm import declarative_base
from sqlalchemy.sql import func

Base = declarative_base()


class Delivery(Base):
    __tablename__ = "deliveries"

    id = Column(Integer, primary_key=True)
    order_id = Column(String(50), nullable=False, index=True)
    gps_mismatch_m = Column(Float, nullable=False)
    dwell_time_sec = Column(Float, nullable=False)
    otp_verified = Column(Integer, nullable=False)
    gps_accuracy_m = Column(Float, nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )


class RiskPrediction(Base):
    __tablename__ = "risk_predictions"

    id = Column(Integer, primary_key=True)

    delivery_id = Column(
        Integer,
        ForeignKey("deliveries.id"),
        nullable=False
    )

    risk_score = Column(Float, nullable=False)
    risk_level = Column(String(20), nullable=False)
    recommended_action = Column(String(100))

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )


class Verification(Base):
    __tablename__ = "verifications"

    id = Column(Integer, primary_key=True)

    prediction_id = Column(
        Integer,
        ForeignKey("risk_predictions.id"),
        nullable=False
    )

    customer_response = Column(String(20))
    status = Column(String(50))
    final_action = Column(String(100))
    reason = Column(Text)

    automatic_penalty = Column(Boolean, default=False)
    automatic_refund = Column(Boolean, default=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )