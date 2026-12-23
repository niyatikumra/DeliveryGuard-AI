
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class DeliveryState(TypedDict, total=False):
    order_id: str
    risk_score: float
    risk_level: str
    customer_response: str
    customer_message: str
    status: str
    final_action: str
    reason: str


def assess_risk(state: DeliveryState):
    return {
        "status": "RISK_ASSESSED"
    }


def accept_delivery(state: DeliveryState):
    return {
        "status": "COMPLETED",
        "final_action": "NO_IMMEDIATE_ACTION",
        "reason": "Low model risk"
    }


def monitor_delivery(state: DeliveryState):
    return {
        "status": "MONITORING",
        "final_action": "MONITOR_DELIVERY",
        "reason": "Moderate model risk"
    }


def request_confirmation(state: DeliveryState):
    message = (
        f"Your order {state['order_id']} "
        "has been marked as delivered. "
        "Have you received your order?"
    )

    return {
        "customer_message": message,
        "status": "AWAITING_CONFIRMATION"
    }


def evidence_review(state: DeliveryState):
    return {
        "status": "REVIEW_REQUIRED",
        "final_action": "HUMAN_REVIEW",
        "reason": "Additional evidence required"
    }


def process_response(state: DeliveryState):
    response = state.get(
        "customer_response", "no_response"
    )

    if response == "yes":
        return {
            "status": "VERIFIED",
            "final_action": "CLOSE_VERIFICATION",
            "reason": "Customer confirmed delivery"
        }

    elif response == "no":
        return {
            "status": "DISPUTED",
            "final_action": "HUMAN_REVIEW",
            "reason": "Customer reported non-delivery"
        }

    else:
        return {
            "status": "PENDING",
            "final_action": "AWAIT_CUSTOMER_RESPONSE",
            "reason": "Customer has not responded"
        }


def route_risk(state: DeliveryState):
    level = state["risk_level"]

    if level == "High":
        return "request_confirmation"

    elif level == "Uncertain":
        return "evidence_review"

    elif level == "Medium":
        return "monitor_delivery"

    elif level == "Low":
        return "accept_delivery"

    else:
        return "evidence_review"


workflow = StateGraph(DeliveryState)

workflow.add_node("assess_risk", assess_risk)
workflow.add_node("accept_delivery", accept_delivery)
workflow.add_node("monitor_delivery", monitor_delivery)
workflow.add_node("request_confirmation", request_confirmation)
workflow.add_node("evidence_review", evidence_review)
workflow.add_node("process_response", process_response)

workflow.add_edge(START, "assess_risk")

workflow.add_conditional_edges(
    "assess_risk",
    route_risk,
    {
        "accept_delivery": "accept_delivery",
        "monitor_delivery": "monitor_delivery",
        "request_confirmation": "request_confirmation",
        "evidence_review": "evidence_review"
    }
)

workflow.add_edge(
    "request_confirmation",
    "process_response"
)

workflow.add_edge("accept_delivery", END)
workflow.add_edge("monitor_delivery", END)
workflow.add_edge("evidence_review", END)
workflow.add_edge("process_response", END)

dispute_agent = workflow.compile()


if __name__ == "__main__":

    test_cases = [
        {
            "order_id": "DG_AGENT_001",
            "risk_score": 0.999,
            "risk_level": "High",
            "customer_response": "no"
        },
        {
            "order_id": "DG_AGENT_002",
            "risk_score": 0.05,
            "risk_level": "Low"
        },
        {
            "order_id": "DG_AGENT_003",
            "risk_score": 0.80,
            "risk_level": "Uncertain"
        },
        {
            "order_id": "DG_AGENT_004",
            "risk_score": 0.85,
            "risk_level": "High",
            "customer_response": "yes"
        },
        {
            "order_id": "DG_AGENT_005",
            "risk_score": 0.90,
            "risk_level": "High",
            "customer_response": "no_response"
        },
        {
            "order_id": "DG_AGENT_006",
            "risk_score": 0.45,
            "risk_level": "Medium"
        }
    ]

    for case in test_cases:

        result = dispute_agent.invoke(case)

        print("\n" + "=" * 50)

        for key, value in result.items():
            print(f"{key}: {value}")

    print("\nAll agent test cases completed!")
