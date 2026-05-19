# Project 9 — Real-time Sentiment Analysis & Customer Support Automation
**SJSU DATA 298B · Spring 2026 · Team 5**

A mini e-commerce store with an AI-powered customer support chat. Customers
log in, browse 50 products, buy items (which create real orders), and ask the
floating chat about orders. The chat now uses the five-model stack from the
training notebook, hosted through a GCP endpoint when configured:
Qwen2.5 intent, Phi-3.5 sentiment, Gemma-3 urgency, Mistral response generation,
and GLiNER NER/OOS. It reads from the same database the storefront writes to.

## Architecture

```
React (port 3000)  ──HTTP──▶  FastAPI (port 8000)
                                  │
                                  ├─▶ GCP model stack API (optional)
                                  │     Qwen + Phi + Gemma + Mistral + GLiNER
                                  ├─▶ order_lookup (read CSV)
                                  └─▶ local model-stack fallback for demos
```

## File layout

```
project9/
├── backend/
│   ├── data/
│   │   ├── products_database.csv         ← 50 products, 6 categories
│   │   ├── orders_database.csv           ← 20 canonical orders for C001
│   │   └── orders_database.canonical.csv ← baseline used by reset_orders.sh
│   ├── tests/
│   │   ├── conftest.py                   ← isolated CSV per test
│   │   └── test_order_lookup.py          ← 17 pytest cases
│   ├── main.py                           ← FastAPI server
│   ├── pipeline.py                       ← model-stack orchestration + order lookup
│   ├── model_stack.py                    ← GCP endpoint client + local fallback
│   ├── order_lookup.py                   ← CSV-backed order queries
│   ├── product_lookup.py                 ← product catalog reader
│   ├── run_demo_scenarios.py             ← runs the 8 spec scenarios live
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example                      ← copy to .env, add GCP endpoint if available
├── frontend/
│   ├── src/
│   │   ├── App.js · index.js · index.css · api.js
│   │   ├── pages/ Login.js · Home.js · Orders.js · Profile.js · Support.js
│   │   └── components/
│   │       Header · ProductCard · ChatMessage · OrderCard · EscalationBanner
│   ├── vite.config.js                    ← exposes process.env.REACT_APP_API_URL
│   ├── .env.development                  ← REACT_APP_API_URL=http://localhost:8000
│   └── .env.production                   ← REACT_APP_API_URL=https://YOUR_CLOUD_RUN_URL
└── scripts/
    └── reset_orders.sh                   ← restore canonical 20 orders before each demo
```

## Multi-page UI

The app has a top nav with four pages:

| Page    | What's there |
|---------|-------------|
| Home    | Welcome banner · category filter · live search · 50-product grid · Buy Now |
| Orders  | Status-filter chips with counts · expandable order rows |
| Profile | Customer card · stats grid · status breakdown bars · model-stack telemetry |
| Support | Full-page AI chat with badges, confidence bars, order cards, escalation banner |

## Run locally

### 1. Backend

```bash
cd backend
cp .env.example .env             # optional: set MODEL_STACK_API_URL
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn main:app --reload --port 8000
```

Smoke test:
```bash
curl http://localhost:8000/health
curl http://localhost:8000/products | jq length     # 50
curl http://localhost:8000/orders/C001 | jq length  # 20+
```

### 2. Frontend

```bash
cd frontend
npm install
npm start         # opens http://localhost:3000
```

The Login screen pre-fills `C001` — enter any name and hit Enter.

### 3. Run the test suite (optional)

```bash
cd backend
.venv/bin/python -m pytest tests/        # 17 tests, no API key required
.venv/bin/python run_demo_scenarios.py   # live scenarios; GCP endpoint optional
```

### 4. Before each demo — reset orders

```bash
./scripts/reset_orders.sh   # restores canonical 20 orders
```

Run this anytime new orders accumulate from prior demo runs.

## Demo scenarios (all wired)

| # | Prompt | Expected |
|---|--------|----------|
| 1 | `Where is my order 201?` | Real status + ETA + tracking from CSV |
| 2 | `When will my Nike shoes arrive?` | Finds order 201 by product match |
| 3 | `My order 203 is two weeks late and I am really frustrated` | negative + high → escalate=true (red banner) |
| 4 | `I'm not happy but my order 202 did arrive eventually, thanks` | sentiment=neutral (negation rule) |
| 5 | `Someone accessed my account without permission` | urgency=critical → escalate=true |
| 6 | `What is the weather today?` | OOS → polite redirect, no order lookup |
| 7 | Long 5-line complaint with order ID, product, price, tracking | All entities extracted |
| 8 | Buy a product, then ask about it | New order #221+ found instantly with status `Processing` |

## Endpoints

| Method | Path | Body | Returns |
|--------|------|------|---------|
| GET | `/health` | — | `{status, models_loaded}` |
| GET | `/products` | — | list of 50 products |
| GET | `/orders/{customer_id}` | — | list of orders |
| POST | `/orders` | `{customer_id, product_id}` | new order record |
| POST | `/chat` | `{text, history, customer_id}` | full analysis + order + response + usage |
| GET | `/stats` | — | counts, latency, model-stack mode/source telemetry |

## GCP model stack

The backend expects a Cloud Run or Vertex-hosted endpoint in `MODEL_STACK_API_URL`.
It sends JSON requests with `task: "analyze"` for Qwen/Phi/Gemma/GLiNER analysis
and `task: "respond"` for Mistral response generation. If no endpoint is set,
`MODEL_STACK_MODE=auto` uses a local fallback that preserves the same response
shape for demos and testing.

The notebook resources are reflected in `.env.example`:
- `GCP_PROJECT=msda-480608`
- `GCS_BUCKET=msda-480608-pipeline`
- `BQ_DATASET=project9`
- BigQuery table: `msda-480608.project9.inference_logs`

## Chat response shape

```json
{
  "is_oos": false,
  "intent": "track_order",
  "intent_confidence": 0.94,
  "sentiment": "negative",
  "sentiment_confidence": 0.88,
  "sentiment_reasoning": "...",
  "urgency": "high",
  "urgency_confidence": 0.81,
  "entities": [{"text":"201","label":"ORDER_ID"}],
  "escalate": true,
  "order": { "order_id": 201, "status": "Delayed", "...": "..." },
  "response": "I sincerely apologise...",
  "latency_ms": 1240,
  "model_stack": "Qwen2.5+Phi3.5+Gemma3+Mistral7B+GLiNER",
  "model_source": "gcp"
}
```

## Deviations from the original spec

Two intentional deviations, both for compatibility:

1. **Image URLs use `placehold.co`** instead of `via.placeholder.com` (same syntax — the latter was sunset in 2024). `ProductCard` also has an `onError` fallback that shows the product name in a dark tile if any image fails to load.
2. **Frontend uses Vite** instead of CRA (Node 25 compatibility; CRA is EOL'd). The api.js code in the spec is preserved verbatim — `vite.config.js` rewrites `process.env.REACT_APP_API_URL` at build time and reads `.env.development` / `.env.production` exactly as CRA does.

Everything else (file names, component names, the response shape, the demo scenarios) follows the spec closely.

## Deploy (when ready)

Backend → Cloud Run:
```bash
cd backend
gcloud builds submit --tag gcr.io/msda-480608/project9-api
gcloud run deploy project9-api \
  --image gcr.io/msda-480608/project9-api \
  --region us-central1 --allow-unauthenticated --memory 2Gi \
  --set-env-vars MODEL_STACK_API_URL=https://YOUR_MODEL_STACK_SERVICE_URL
```

Frontend → Firebase:
```bash
cd frontend
# Update .env.production with your Cloud Run URL
npm run build
firebase deploy   # serves dist/
```
