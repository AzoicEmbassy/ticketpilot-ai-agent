# TicketPilot — Week 1: Tool-Calling LLM Agent

A minimal, end-to-end tool-calling LLM implementation built for Week 1 of the **SkillMe AI Engineer Internship**. Instead of guessing or hallucinating order details, the LLM inspects a structured tool schema, requests a local Python function call (`lookup_order_status`), executes it against a mock order database, and synthesizes a grounded final response.

---

## How Tool Calling Works (Two-Turn Loop)

1. **Tool Registration:** The client sends the user's prompt alongside a JSON schema describing `lookup_order_status(order_id: str)`.
2. **Turn 1 — Model Decision:** The LLM detects that it needs external data and outputs a structured `function_call` (`name="lookup_order_status"`, `args={"order_id": "A123"}`) instead of raw text.
3. **Local Execution (Glue Code):** Python intercepts the `function_call`, runs `lookup_order_status("A123")`, and returns a structured dictionary (or `{"status": "not found"}` for unknown IDs).
4. **Turn 2 — Grounded Synthesis:** The tool output is appended to the conversation history and sent back to the model, which generates an accurate natural-language reply.

---

## Project Structure

```text
week1-tool-calling/
├── .env                  # Secret API key (ignored by Git)
├── .gitignore            # Excludes .env and __pycache__
├── main.py               # Python tool-calling implementation
├── workflow.json         # Exported n8n AI Agent tool-calling workflow (optional)
└── README.md             # Project documentation
Build & Document the Equivalent n8n Workflow
Note that the SkillMe Week 1 rubric specifically requires a **Python script** (`main.py`) that prints the raw API response before the final answer, so make sure your Python script is the centerpiece of your submission. Adding an **n8n workflow** alongside it is a great bonus to demonstrate visual agent orchestration.

#### A. Node-by-Node n8n Workflow Setup
1. **Chat Trigger (`When chat message received`):** Starts the conversation when you send a test prompt like `"What's the status of order A123?"`.
2. **AI Agent Node (Tools Agent):**
   * **System Prompt:** *"You are a support assistant. Always use the `lookup_order_status` tool to check order details. Never guess an order status. If the tool returns 'not found', tell the user clearly."*
   * **Chat Model sub-node:** Connect **Google Gemini Chat Model** (`gemini-2.5-flash`) using your Gemini API credential.
   * **Tool sub-node (`Code Tool` or `Custom n8n Workflow Tool`):**
     * **Name:** `lookup_order_status`
     * **Description:** `Look up the current shipping status of an order by its order ID.`
     * **Input Schema:** Define `order_id` (`string`, required).
     * **JavaScript Code inside the Code Tool:**
       ```javascript
       const orders = {
         A123: { status: "Shipped", carrier: "DHL", eta: "2026-12-10" },
         B456: { status: "Processing", carrier: "Pending", eta: "2026-12-12" },
         C789: { status: "Delivered", carrier: "FedEx", eta: "2026-12-05" },
         D101: { status: "Out for Delivery", carrier: "TCS", eta: "Today" },
         E202: { status: "Cancelled", carrier: "N/A", eta: "N/A" }
       };

       const id = (query.order_id || "").trim().toUpperCase();
       if (!orders[id]) {
         return JSON.stringify({ order_id: id, status: "not found" });
       }
       return JSON.stringify({ order_id: id, ...orders[id] });
       ```

#### B. How to Add the n8n Workflow to Your VS Code Repo
1. In n8n, open your workflow menu (**⋯ → Download**) to export it as `workflow.json`.
2. Strip any credential IDs/names if prompted, and save `workflow.json` inside your VS Code project folder alongside `main.py`.
3. Take a clean screenshot of the n8n canvas showing the **Chat Trigger → AI Agent → Gemini Chat Model + `lookup_order_status` Tool**,