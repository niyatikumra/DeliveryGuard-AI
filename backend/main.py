
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
from typing import Literal
from sqlalchemy.orm import Session
from sqlalchemy import select

from agents.dispute_agent import dispute_agent
from backend.crud import save_verification
from backend.database import engine
from backend.models import Delivery, RiskPrediction, Verification

import pandas as pd
import joblib
import json


BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="DeliveryGuard AI",
    description="Simulated Intelligent Delivery Verification System",
    version="3.0.0"
)

model = joblib.load(
    BASE_DIR / "models" / "random_forest.pkl"
)

with open(BASE_DIR / "models" / "risk_config.json") as file:
    config = json.load(file)

features = config["features"]
threshold = config["threshold"]


class DeliveryEvidence(BaseModel):

    order_id: str = Field(min_length=1, max_length=50)

    gps_mismatch_m: float = Field(
        ge=0, allow_inf_nan=False
    )

    dwell_time_sec: float = Field(
        ge=0, allow_inf_nan=False
    )

    otp_verified: int = Field(ge=0, le=1)

    gps_accuracy_m: float = Field(
        gt=0, allow_inf_nan=False
    )


class VerificationRequest(DeliveryEvidence):

    customer_response: Literal[
        "yes", "no", "no_response"
    ] = "no_response"


def calculate_risk(data: DeliveryEvidence):

    input_data = pd.DataFrame(
        [data.model_dump()]
    )[features]

    risk_score = float(
        model.predict_proba(input_data)[0][1]
    )

    if data.gps_accuracy_m > 50:
        risk_level = "Uncertain"
        action = "ADDITIONAL_EVIDENCE_REVIEW"

    elif risk_score >= threshold:
        risk_level = "High"
        action = "CUSTOMER_VERIFICATION"

    elif risk_score >= 0.30:
        risk_level = "Medium"
        action = "MONITOR_DELIVERY"

    else:
        risk_level = "Low"
        action = "NO_IMMEDIATE_ACTION"

    return {
        "order_id": data.order_id,
        "risk_score": round(risk_score, 4),
        "risk_level": risk_level,
        "threshold": threshold,
        "recommended_action": action,
        "automatic_penalty": False,
        "simulation": True
    }


@app.get("/")
def home():

    return {
        "project": "DeliveryGuard AI",
        "status": "Running",
        "version": "3.0.0",
        "mode": "Simulation",
        "agent": "LangGraph",
        "database": "PostgreSQL"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": config["model"],
        "threshold": threshold,
        "agent": "LangGraph"
    }


@app.post("/predict")
def predict_delivery(data: DeliveryEvidence):

    prediction = calculate_risk(data)

    delivery_id = save_verification(
        data.model_dump(),
        prediction
    )

    return {
        **prediction,
        "database_id": delivery_id,
        "saved_to_database": True
    }


@app.post("/verify")
def verify_delivery(data: VerificationRequest):

    prediction = calculate_risk(data)

    agent_input = {
        "order_id": data.order_id,
        "risk_score": prediction["risk_score"],
        "risk_level": prediction["risk_level"]
    }

    if prediction["risk_level"] == "High":

        agent_input["customer_response"] = (
            data.customer_response
        )

    agent_result = dispute_agent.invoke(agent_input)

    delivery_id = save_verification(
        data.model_dump(),
        prediction,
        agent_result
    )

    return {
        "prediction": prediction,
        "verification": agent_result,
        "database_id": delivery_id,
        "saved_to_database": True,
        "automatic_penalty": False,
        "automatic_refund": False,
        "simulation": True
    }


@app.get("/deliveries")
def get_deliveries():

    with Session(engine) as session:

        records = session.scalars(
            select(Delivery)
            .order_by(Delivery.id.desc())
            .limit(100)
        ).all()

        return [
            {
                "id": record.id,
                "order_id": record.order_id,
                "gps_mismatch_m": record.gps_mismatch_m,
                "dwell_time_sec": record.dwell_time_sec,
                "otp_verified": record.otp_verified,
                "gps_accuracy_m": record.gps_accuracy_m,
                "created_at": record.created_at
            }
            for record in records
        ]


@app.get("/deliveries/{delivery_id}")
def get_delivery(delivery_id: int):

    with Session(engine) as session:

        delivery = session.get(
            Delivery, delivery_id
        )

        if delivery is None:

            raise HTTPException(
                status_code=404,
                detail="Delivery not found"
            )

        predictions = session.scalars(
            select(RiskPrediction)
            .where(
                RiskPrediction.delivery_id == delivery_id
            )
        ).all()

        results = []

        for prediction in predictions:

            verifications = session.scalars(
                select(Verification)
                .where(
                    Verification.prediction_id
                    == prediction.id
                )
            ).all()

            results.append({
                "risk_score": prediction.risk_score,
                "risk_level": prediction.risk_level,
                "recommended_action":
                    prediction.recommended_action,
                "verifications": [
                    {
                        "customer_response":
                            v.customer_response,
                        "status": v.status,
                        "final_action": v.final_action,
                        "reason": v.reason,
                        "automatic_penalty":
                            v.automatic_penalty,
                        "automatic_refund":
                            v.automatic_refund
                    }
                    for v in verifications
                ]
            })

        return {
            "database_id": delivery.id,
            "order_id": delivery.order_id,
            "predictions": results
        }