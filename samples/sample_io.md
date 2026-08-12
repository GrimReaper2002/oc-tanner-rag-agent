# Sample Input / Output

Real, unedited request/response pairs captured against a running server
(`uvicorn app.main:app --port 8000`) over the ingested Acme Corp policy document.
`score` values are raw cosine similarities from the retriever.

Health check first:

```powershell
curl.exe http://localhost:8000/health
# {"status":"ok","index_loaded":true,"chunk_count":13}
```

---

## 1. Factual — refund window + restocking fee

Demonstrates: retrieves the precise planted qualifiers — "delivery date" (not order
date), the **10%** restocking fee, "opened" electronics, "over $500".

```powershell
curl.exe -s -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{\"session_id\":\"demo-factual\",\"message\":\"What is the refund window, and is there a restocking fee?\"}'
```

```json
{
  "session_id": "demo-factual",
  "response": "Customers may request a full refund within 30 days of the delivery date. A 10% restocking fee applies to opened electronics over $500, while unopened electronics are exempt from the restocking fee. There is no restocking fee for clothing and apparel.",
  "sources": [
    {"section": "1. REFUNDS AND RETURNS", "score": 0.5419406294822693},
    {"section": "1. REFUNDS AND RETURNS", "score": 0.5188708305358887},
    {"section": "1. REFUNDS AND RETURNS", "score": 0.49850788712501526},
    {"section": "2. SHIPPING AND DELIVERY", "score": 0.35015809535980225}
  ]
}
```

---

## 2. Synthesis — subscription & billing policy

Demonstrates: covers auto-renewal, the 24-hour cancellation window, retry-then-pause,
the 30-day reactivation window, and proration — synthesized in its own words, not a
verbatim section dump.

```powershell
curl.exe -s -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{\"session_id\":\"demo-synth\",\"message\":\"Summarize the subscription and billing policy.\"}'
```

```json
{
  "session_id": "demo-synth",
  "response": "Subscription plans at Acme Corp renew automatically on a monthly or annual basis, depending on the selected plan. Customers can cancel their subscriptions anytime via their account dashboard, but must do so at least 24 hours before the renewal date to avoid being charged for the next cycle. Cancellation does not provide a retroactive refund for the current billing period, except as required by local law.\n\nIf a payment fails, it will be retried automatically up to three times over seven days. If all retries fail, the subscription is paused and the customer is notified by email. The subscription can be reactivated within 30 days by updating the payment method; after 30 days, it is canceled and any saved preferences are deleted.\n\nAnnual plans purchased mid-cycle are prorated based on the remaining days, while monthly plans are not prorated.",
  "sources": [
    {"section": "4. SUBSCRIPTIONS AND BILLING", "score": 0.6816943287849426},
    {"section": "4. SUBSCRIPTIONS AND BILLING", "score": 0.6364730596542358},
    {"section": "Preamble", "score": 0.42591744661331177},
    {"section": "6. PRIVACY AND DATA", "score": 0.34033429622650146}
  ]
}
```

---

## 3. Refusal — question the document doesn't answer

Demonstrates: no chunk clears the cosine threshold, so the deterministic route sends
the turn to `refuse`. No policy is invented and it doesn't pivot to the loyalty program.

```powershell
curl.exe -s -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{\"session_id\":\"demo-refuse\",\"message\":\"Do you offer student discounts?\"}'
```

```json
{
  "session_id": "demo-refuse",
  "response": "I couldn't find anything about that in Acme Corp's policy documents, so I can't answer it reliably. Those documents cover refunds and returns, shipping and delivery, warranty and repairs, subscriptions and billing, the loyalty program, privacy and data, and customer support. Try rephrasing your question around one of those topics.",
  "sources": []
}
```

---

## 4. Multi-turn follow-up — same `session_id`

Demonstrates: `contextualize` rewrites "What about clothing?" into a standalone query
using turn 1's history, so turn 2 answers about **clothing** returns (unworn, tags
attached, no restocking fee) rather than repeating the electronics answer.

### Turn 1

```powershell
curl.exe -s -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{\"session_id\":\"demo-convo\",\"message\":\"What is the refund policy for electronics?\"}'
```

```json
{
  "session_id": "demo-convo",
  "response": "Electronics must be returned in original packaging with all accessories. A 10% restocking fee applies to opened electronics over $500. Unopened electronics are exempt from the restocking fee. Customers may request a full refund within 30 days of the delivery date. Refunds are processed within 5-7 business days to the original payment method once the returned item is received and inspected. To initiate a refund, customers must contact support@acmecorp.example with their order number and reason for return within the 30-day window.",
  "sources": [
    {"section": "1. REFUNDS AND RETURNS", "score": 0.6923923492431641},
    {"section": "1. REFUNDS AND RETURNS", "score": 0.5868379473686218},
    {"section": "1. REFUNDS AND RETURNS", "score": 0.549711287021637},
    {"section": "3. WARRANTY AND REPAIRS", "score": 0.4423813819885254}
  ]
}
```

### Turn 2 (same session)

```powershell
curl.exe -s -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{\"session_id\":\"demo-convo\",\"message\":\"What about clothing?\"}'
```

```json
{
  "session_id": "demo-convo",
  "response": "Clothing and apparel must be unworn with tags attached for a return. No restocking fee applies. Customers may request a full refund within 30 days of the delivery date.",
  "sources": [
    {"section": "1. REFUNDS AND RETURNS", "score": 0.6149490475654602},
    {"section": "1. REFUNDS AND RETURNS", "score": 0.5983496904373169},
    {"section": "1. REFUNDS AND RETURNS", "score": 0.5130027532577515}
  ]
}
```

---

## 5. Edge probe — answerable "no"

Demonstrates: "Do you ship to Germany?" is answerable from the shipping section
(US/Canada only), so it answers rather than refusing — the threshold is tuned not to
reject genuine questions.

```powershell
curl.exe -s -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{\"session_id\":\"demo-de\",\"message\":\"Do you ship to Germany?\"}'
```

```json
{
  "session_id": "demo-de",
  "response": "No, Acme Corp does not ship to Germany. They only ship within the United States and Canada.",
  "sources": [
    {"section": "2. SHIPPING AND DELIVERY", "score": 0.3527134656906128}
  ]
}
```

---

## 6. Edge probe — the case the threshold can't catch

Demonstrates: the *prompt contract* (not the threshold) prevents fabrication. The
right section is retrieved, but it gives no number, so the answer says pricing "varies"
instead of inventing a figure.

```powershell
curl.exe -s -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{\"session_id\":\"demo-ext\",\"message\":\"How much does the Extended Protection Plan cost?\"}'
```

```json
{
  "session_id": "demo-ext",
  "response": "The pricing for the Extended Protection Plan varies by product category and is displayed at the time of purchase.",
  "sources": [
    {"section": "3. WARRANTY AND REPAIRS", "score": 0.60577392578125},
    {"section": "4. SUBSCRIPTIONS AND BILLING", "score": 0.33960750699043274}
  ]
}
```

---

## 7. Validation — empty message → 422

Demonstrates: the request contract is enforced by pydantic before any model call.

```powershell
curl.exe -s -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{\"session_id\":\"demo-x\",\"message\":\"\"}'
```

```json
{"detail":[{"type":"string_too_short","loc":["body","message"],"msg":"String should have at least 1 character","input":"","ctx":{"min_length":1}}]}
```
HTTP 422.

---

## 8. Failure handling — missing index → 503

With `vectorstore/` deleted and the server restarted, it starts in a degraded state
(rather than crashing) and every `/chat` call returns 503 pointing at the ingest script.

```powershell
curl.exe http://localhost:8000/health
# {"status":"degraded","index_loaded":false,"chunk_count":0}

curl.exe -s -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{\"session_id\":\"z\",\"message\":\"What is the refund window?\"}'
# HTTP 503
# {"detail":"Vector index is not loaded. Run the ingest script: python -m scripts.ingest --source data/acme_corp_customer_policies.txt"}
```
