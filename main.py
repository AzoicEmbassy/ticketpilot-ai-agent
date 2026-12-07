import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Load environment variables
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 2. Sample order database (5-6 fake orders)
ORDERS_DB = {
    "A123": {"status": "Shipped", "carrier": "DHL", "eta": "2026-12-10"},
    "B456": {"status": "Processing", "carrier": "Pending", "eta": "2026-12-12"},
    "C789": {"status": "Delivered", "carrier": "FedEx", "eta": "2026-12-05"},
    "D101": {"status": "Out for Delivery", "carrier": "TCS", "eta": "Today"},
    "E202": {"status": "Cancelled", "carrier": "N/A", "eta": "N/A"},
}

# 3. Local Python tool function
def lookup_order_status(order_id: str) -> dict:
    """Look up the current shipping status of an order by its order ID."""
    order = ORDERS_DB.get(order_id.strip().upper())
    if not order:
        return {"order_id": order_id, "status": "not found"}
    return {"order_id": order_id.strip().upper(), **order}

# 4. Explicit Tool Schema (JSON declaration)
order_status_declaration = types.FunctionDeclaration(
    name="lookup_order_status",
    description="Look up the current shipping status, carrier, and ETA of an order by its order ID.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "order_id": types.Schema(
                type=types.Type.STRING,
                description="The unique order identifier, such as A123 or B456.",
            )
        },
        required=["order_id"],
    ),
)

tools = [types.Tool(function_declarations=[order_status_declaration])]

def run_agent(user_prompt: str):
    print(f"\n{'='*60}")
    print(f"USER: {user_prompt}")
    print(f"{'='*60}")

    # Maintain conversation history
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_prompt)],
        )
    ]

    # TURN 1: Send prompt + tool schema to the LLM
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(
            tools=tools,
            temperature=0.0,
        ),
    )

    print("\n[RAW TURN 1 RESPONSE PARTS]:")
    model_parts = response.candidates[0].content.parts
    for part in model_parts:
        print(part)

    # Append the model's function_call message to history
    contents.append(response.candidates[0].content)

    # Check if the model requested a tool call
    tool_called = False
    for part in model_parts:
        if part.function_call:
            tool_called = True
            fn_name = part.function_call.name
            fn_args = dict(part.function_call.args)

            print(f"\n[EXECUTING LOCAL FUNCTION]: {fn_name}({fn_args})")

            if fn_name == "lookup_order_status":
                result = lookup_order_status(**fn_args)
            else:
                result = {"error": f"Unknown tool: {fn_name}"}

            print(f"[TOOL OUTPUT]: {result}")

            # Append tool response to conversation history
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=fn_name,
                            response=result,
                        )
                    ],
                )
            )

    # TURN 2: Send tool result back to the model for the final answer
    if tool_called:
        final_response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(tools=tools),
        )
        print(f"\nASSISTANT: {final_response.text}")
    else:
        print(f"\nASSISTANT: {response.text}")

if __name__ == "__main__":
    # Test 1: Known order ID
    run_agent("What's the status of order E202?")
