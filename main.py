import argparse
import json
import os
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
REQUEST_INTERVAL_SECONDS = 4.2
last_request_at: float | None = None

ORDERS_DB = {
    "A123": {
        "status": "Shipped",
        "carrier": "DHL",
        "eta": "2026-12-10",
        "final_sale": False,
    },
    "B456": {"status": "Processing", "carrier": "Pending", "eta": "2026-12-12"},
    "C789": {
        "status": "Delivered",
        "carrier": "FedEx",
        "eta": "2026-12-05",
        "delivered_date": "2026-12-05",
        "final_sale": False,
    },
    "D101": {"status": "Out for Delivery", "carrier": "TCS", "eta": "Today"},
    "E202": {
        "status": "Cancelled",
        "carrier": "N/A",
        "eta": "N/A",
        "final_sale": False,
    },
    "F303": {
        "status": "Delivered",
        "carrier": "UPS",
        "eta": "2026-10-15",
        "delivered_date": "2026-10-15",
        "final_sale": False,
    },
    "G404": {
        "status": "Delivered",
        "carrier": "FedEx",
        "eta": "2026-12-03",
        "delivered_date": "2026-12-03",
        "final_sale": True,
    },
}

TRIAGE_SYSTEM_PROMPT = """You are TicketPilot, a careful customer-support triage assistant.
For every ticket, first call classify_ticket_category with the ticket subject and body.
Whenever the ticket contains an order ID or mentions a refund, call both
lookup_order_status and check_refund_eligibility with the stated order ID. Never
guess order details or refund eligibility. If a refund is mentioned without an
order ID, do not invent one; explain that the customer must provide it.
Use tool results as the source of truth. If an order ID is not found, say so and
ask the customer to confirm it. If ticket details conflict or are ambiguous,
state the conflicting customer report and system record without choosing one
as correct, then ask one concise clarifying question or say the discrepancy
needs investigation. Do not give reassurance or invent an explanation for a
conflict. Do not mention refund eligibility unless the customer asks about a
refund or return, and do not request an order ID for unrelated product help.
Finish with exactly these labeled sections:
Suggested Category: <billing, shipping, bug, or other>
Customer Reply: <concise, polite customer-facing response>"""


def _function_declaration(name: str, description: str, argument: str, argument_description: str):
    return types.FunctionDeclaration(
        name=name,
        description=description,
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                argument: types.Schema(
                    type=types.Type.STRING,
                    description=argument_description,
                )
            },
            required=[argument],
        ),
    )


order_status_declaration = _function_declaration(
    "lookup_order_status",
    "Look up the current shipping status, carrier, and ETA of an order.",
    "order_id",
    "The unique order identifier, such as A123 or C789.",
)
ticket_category_declaration = _function_declaration(
    "classify_ticket_category",
    "Classify ticket text as billing, shipping, bug, or other using keyword rules.",
    "text",
    "The ticket subject and body to classify.",
)
refund_eligibility_declaration = _function_declaration(
    "check_refund_eligibility",
    "Check whether an order qualifies for a refund under the mock order rules.",
    "order_id",
    "The unique order identifier supplied by the customer.",
)

tools = [
    types.Tool(
        function_declarations=[
            order_status_declaration,
            ticket_category_declaration,
            refund_eligibility_declaration,
        ]
    )
]


def lookup_order_status(order_id: str) -> dict:
    """Look up the current shipping status of an order by its order ID."""
    normalized_id = order_id.strip().upper()
    order = ORDERS_DB.get(normalized_id)
    if not order:
        return {"order_id": normalized_id, "status": "not found"}
    return {"order_id": normalized_id, **order}


def classify_ticket_category(text: str) -> dict:
    """Classify ticket text using simple, deterministic keyword rules."""
    normalized_text = text.casefold()
    keyword_groups = (
        ("billing", ("refund", "billing", "charged", "charge", "invoice", "payment", "paid")),
        (
            "shipping",
            (
                "shipping",
                "delivery",
                "delivered",
                "tracking",
                "shipment",
                "shipped",
                "in transit",
                "package says delivered",
                "package not received",
                "missing package",
            ),
        ),
        ("bug", ("bug", "crash", "error", "broken", "app", "website", "login", "not working")),
    )
    for category, keywords in keyword_groups:
        if any(keyword in normalized_text for keyword in keywords):
            return {"category": category}
    return {"category": "other"}


def check_refund_eligibility(order_id: str) -> dict:
    """Check delivery age and final-sale status for refund eligibility."""
    normalized_id = order_id.strip().upper()
    order = ORDERS_DB.get(normalized_id)
    if not order:
        return {
            "order_id": normalized_id,
            "eligible": False,
            "reason": "Order ID not found; confirm the order ID before assessing eligibility.",
            "order_details": None,
        }

    details = {"order_id": normalized_id, **order}
    delivered_date = order.get("delivered_date")
    if order.get("final_sale", False):
        reason = "This order is marked final sale and is not eligible for a refund."
        eligible = False
    elif not delivered_date:
        reason = "The order has not been delivered, so the 30-day return window has not started."
        eligible = False
    else:
        days_since_delivery = (date.today() - date.fromisoformat(delivered_date)).days
        eligible = 0 <= days_since_delivery <= 30
        if eligible:
            reason = f"Delivered {days_since_delivery} day(s) ago and is within the 30-day refund window."
        else:
            reason = f"Delivered {days_since_delivery} day(s) ago and is outside the 30-day refund window."
    return {
        "order_id": normalized_id,
        "eligible": eligible,
        "reason": reason,
        "order_details": details,
    }


def _dispatch_tool(name: str, arguments: dict) -> dict:
    if name == "lookup_order_status":
        order_id = arguments.get("order_id")
        if not isinstance(order_id, str):
            return {"error": "lookup_order_status requires a string order_id"}
        return lookup_order_status(order_id)
    if name == "classify_ticket_category":
        text = arguments.get("text")
        if not isinstance(text, str):
            return {"error": "classify_ticket_category requires string text"}
        return classify_ticket_category(text)
    if name == "check_refund_eligibility":
        order_id = arguments.get("order_id")
        if not isinstance(order_id, str):
            return {"error": "check_refund_eligibility requires a string order_id"}
        return check_refund_eligibility(order_id)
    return {"error": f"Unknown tool: {name}"}


def _stuck_tool_response():
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_function_call(
                            name="classify_ticket_category",
                            args={"text": "Please review this support request."},
                        )
                    ],
                )
            )
        ],
        text=None,
    )


def _generate_content(contents: list[types.Content]):
    global last_request_at
    if last_request_at is not None:
        remaining_delay = REQUEST_INTERVAL_SECONDS - (time.monotonic() - last_request_at)
        if remaining_delay > 0:
            print(f"[RATE LIMIT] Waiting {remaining_delay:.1f}s before the next Gemini request.")
            time.sleep(remaining_delay)
    last_request_at = time.monotonic()
    return client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(
            tools=tools,
            temperature=0.0,
            system_instruction=TRIAGE_SYSTEM_PROMPT,
        ),
    )


def run_agent(user_prompt: str, *, test_cap: bool = False) -> None:
    print(f"\n{'=' * 72}\nUSER: {user_prompt}\n{'=' * 72}")
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_prompt)],
        )
    ]
    max_rounds = 5

    for round_number in range(1, max_rounds + 1):
        print(f"\n[ROUND {round_number}/{max_rounds}]")
        if test_cap:
            response = _stuck_tool_response()
        else:
            response = _generate_content(contents)

        candidates = response.candidates or []
        if not candidates or candidates[0].content is None:
            raise RuntimeError(f"Gemini returned no content in round {round_number}")
        model_content = candidates[0].content
        model_parts = model_content.parts or []
        contents.append(model_content)
        function_calls = [part.function_call for part in model_parts if part.function_call]
        if not function_calls:
            print(f"\nASSISTANT: {response.text or ''}")
            return

        for part in model_parts:
            if part.text:
                print(f"[MODEL TEXT] {part.text}")
        for function_call in function_calls:
            function_name = function_call.name
            arguments = dict(function_call.args or {})
            print(f"\n[TOOL CALL] {function_name}({json.dumps(arguments, ensure_ascii=False)})")
            result = _dispatch_tool(function_name, arguments)
            print(f"[TOOL RESULT] {json.dumps(result, ensure_ascii=False)}")
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=function_name,
                            response=result,
                        )
                    ],
                )
            )

    print(f"\nWARNING: Safety cap ({max_rounds} rounds) reached")


def load_tickets(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as tickets_file:
        tickets = json.load(tickets_file)
    if not isinstance(tickets, list):
        raise ValueError(f"{path} must contain a JSON array of tickets")
    return tickets


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Week 2 multi-tool ticket triage agent.")
    parser.add_argument(
        "--test-cap",
        action="store_true",
        help="Simulate a model that keeps requesting a tool to verify the five-round safety cap.",
    )
    args = parser.parse_args()

    if args.test_cap:
        run_agent("Simulated ticket for safety-cap testing.", test_cap=True)
        return

    tickets = load_tickets(Path(__file__).with_name("tickets.json"))
    for ticket in tickets:
        run_agent(json.dumps(ticket, ensure_ascii=False))


if __name__ == "__main__":
    main()
