# TicketPilot — Week 2: Multi-Tool Triage Agent

TicketPilot triages support tickets with a Gemini tool-calling loop and three
local tools:

- `classify_ticket_category(text)` assigns `billing`, `shipping`, `bug`, or
  `other` using keyword rules.
- `lookup_order_status(order_id)` returns mock shipping details.
- `check_refund_eligibility(order_id)` checks whether a known order was
  delivered within the last 30 days and is not final sale.

The explicit system prompt requires classification first, both order lookups
when an order ID or refund is mentioned, and a final response with
`Suggested Category` and `Customer Reply` sections. The loop records each
model round, tool call, arguments, and result, and stops after five rounds.
Gemini requests are spaced 4.2 seconds apart to stay below the common
15-requests-per-minute free-tier quota.

## Run

Set `GEMINI_API_KEY` in `.env`, then run:

```powershell
python main.py
```

By default, the script reads `tickets.json` and processes all 12 sample
tickets. Run the deterministic cap test without making an API request with:

```powershell
python main.py --test-cap
```

The cap test simulates repeated tool calls and should end with
`WARNING: Safety cap (5 rounds) reached`.
