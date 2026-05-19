"""GCP-backed five-model support stack from the training notebook.

The Colab notebook trains/evaluates this stack:
Qwen2.5 intent, Phi-3.5 sentiment, Gemma-3 urgency, Mistral response
generation, and GLiNER NER/OOS. In production this module calls a Cloud Run or
Vertex-hosted endpoint that serves those models. For local demos it provides a
small rule fallback with the same response shape, so the app has no external
LLM key requirement for local demos.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import product_lookup

MODEL_STACK_NAME = "Qwen2.5+Phi3.5+Gemma3+Mistral7B+GLiNER"
MODEL_STACK = [
    {"name": "Qwen2.5-3B-Instruct", "task": "intent_classification"},
    {"name": "Phi-3.5-mini-instruct", "task": "sentiment_analysis"},
    {"name": "Gemma-3-1B-it", "task": "urgency_detection"},
    {"name": "Mistral-7B-Instruct-v0.3", "task": "response_generation"},
    {"name": "GLiNER-large-v2.1", "task": "ner_oos_gate"},
]

GCP_PROJECT = os.environ.get("GCP_PROJECT", "msda-480608")
GCS_BUCKET = os.environ.get("GCS_BUCKET", "msda-480608-pipeline")
BQ_DATASET = os.environ.get("BQ_DATASET", "project9")
MODEL_STACK_API_URL = os.environ.get("MODEL_STACK_API_URL", "").strip()
MODEL_STACK_API_KEY = os.environ.get("MODEL_STACK_API_KEY", "").strip()
MODEL_STACK_MODE = os.environ.get("MODEL_STACK_MODE", "auto").strip().lower()
MODEL_STACK_TIMEOUT_S = float(os.environ.get("MODEL_STACK_TIMEOUT_S", "12"))

ECOM_KEYWORDS = {
    "account",
    "buy",
    "cancel",
    "card",
    "cart",
    "charge",
    "damaged",
    "delivery",
    "fraud",
    "invoice",
    "item",
    "missing",
    "order",
    "package",
    "payment",
    "product",
    "purchase",
    "refund",
    "return",
    "shipping",
    "track",
    "wrong",
}

STATUS_ALIASES = {
    "processing": "Processing",
    "in transit": "In Transit",
    "out for delivery": "Out for Delivery",
    "delivered": "Delivered",
    "delayed": "Delayed",
    "cancelled": "Cancelled",
    "canceled": "Cancelled",
    "returned": "Returned",
}


def get_status() -> dict[str, Any]:
    """Return model-stack readiness details for /health."""
    return {
        "models_loaded": bool(MODEL_STACK_API_URL) or MODEL_STACK_MODE != "remote",
        "mode": "gcp" if MODEL_STACK_API_URL else "local-fallback",
        "endpoint_configured": bool(MODEL_STACK_API_URL),
        "gcp_project": GCP_PROJECT,
        "gcs_bucket": GCS_BUCKET,
        "bigquery_table": f"{GCP_PROJECT}.{BQ_DATASET}.inference_logs",
        "model_stack": MODEL_STACK,
    }


def analyze_message(text: str, history: list, customer_id: str) -> dict[str, Any]:
    """Run GLiNER/Qwen/Phi/Gemma analysis through GCP, or local fallback."""
    payload = {
        "task": "analyze",
        "text": text,
        "history": history or [],
        "customer_id": customer_id,
        "model_stack": MODEL_STACK_NAME,
    }
    remote = _call_remote(payload)
    if remote is not None:
        return _normalize_analysis(remote, source="gcp")
    return _normalize_analysis(_local_analyze(text), source="local-fallback")


def generate_response(
    text: str,
    analysis: dict[str, Any],
    matched_orders: list[dict],
) -> str:
    """Run Mistral response generation through GCP, or local fallback."""
    payload = {
        "task": "respond",
        "text": text,
        "analysis": analysis,
        "orders": matched_orders,
        "model_stack": MODEL_STACK_NAME,
    }
    remote = _call_remote(payload)
    if remote is not None:
        response = remote.get("response") if isinstance(remote, dict) else None
        if isinstance(response, str) and response.strip():
            return response.strip()
    return _local_response(text, analysis, matched_orders)


def _call_remote(payload: dict[str, Any]) -> dict[str, Any] | None:
    if not MODEL_STACK_API_URL:
        if MODEL_STACK_MODE == "remote":
            raise RuntimeError("MODEL_STACK_API_URL is required when MODEL_STACK_MODE=remote")
        return None

    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if MODEL_STACK_API_KEY:
        headers["Authorization"] = f"Bearer {MODEL_STACK_API_KEY}"

    req = Request(MODEL_STACK_API_URL, data=body, headers=headers, method="POST")
    try:
        with urlopen(req, timeout=MODEL_STACK_TIMEOUT_S) as res:
            return json.loads(res.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        if MODEL_STACK_MODE == "remote":
            raise RuntimeError(f"GCP model stack request failed: {exc}") from exc
        return None


def _normalize_analysis(data: dict[str, Any], *, source: str) -> dict[str, Any]:
    entities = data.get("entities") or []
    normalized_entities = []
    for ent in entities if isinstance(entities, list) else []:
        if not isinstance(ent, dict):
            continue
        label = str(ent.get("label", "")).upper()
        label = {
            "ORDER_ID": "ORDER_ID",
            "ORDER": "ORDER_ID",
            "ORDER_NUMBER": "ORDER_ID",
            "TRACKING_NUMBER": "TRACKING",
            "TRACKING_ID": "TRACKING",
            "PRODUCT": "PRODUCT",
            "BRAND": "BRAND",
            "STATUS": "STATUS",
            "DELIVERY_WINDOW": "DELIVERY_WINDOW",
        }.get(label, label)
        text = str(ent.get("text", "")).strip()
        if text and label:
            normalized_entities.append({"text": text, "label": label})

    sentiment = str(data.get("sentiment", "neutral")).lower()
    urgency = str(data.get("urgency", "normal")).lower()
    intent = str(data.get("intent", "general_inquiry")).lower()
    escalate = (
        urgency == "critical"
        or (urgency == "high" and sentiment == "negative")
        or intent in {"complaint", "contact_human_agent", "account_security"}
    )

    return {
        "is_oos": bool(data.get("is_oos", False)),
        "oos_reason": data.get("oos_reason"),
        "intent": intent,
        "intent_confidence": _confidence(data, "intent"),
        "sentiment": sentiment,
        "sentiment_confidence": _confidence(data, "sentiment"),
        "sentiment_reasoning": data.get("sentiment_reasoning")
        or f"Predicted by {source} Phi-3.5 sentiment model.",
        "urgency": urgency,
        "urgency_confidence": _confidence(data, "urgency"),
        "entities": normalized_entities,
        "escalate": bool(data.get("escalate", escalate)),
        "model_stack": MODEL_STACK_NAME,
        "model_source": source,
    }


def _confidence(data: dict[str, Any], key: str) -> float:
    for field in (f"{key}_confidence", f"{key}_conf"):
        try:
            return round(float(data.get(field)), 3)
        except (TypeError, ValueError):
            pass
    return 0.72


def _local_analyze(text: str) -> dict[str, Any]:
    lower = text.lower()
    entities = _extract_entities(text)
    has_ecom_term = any(word in lower for word in ECOM_KEYWORDS)
    has_anchor_entity = any(
        ent.get("label") not in {"DELIVERY_WINDOW", "STATUS"} for ent in entities
    )
    is_oos = not has_ecom_term and not has_anchor_entity

    if is_oos:
        return {
            "is_oos": True,
            "oos_reason": "No ecommerce/order/account terms or entities detected.",
            "intent": "out_of_scope",
            "intent_confidence": 0.86,
            "sentiment": "neutral",
            "sentiment_confidence": 0.78,
            "urgency": "normal",
            "urgency_confidence": 0.8,
            "entities": entities,
            "escalate": False,
        }

    intent = _classify_intent(lower)
    sentiment, sentiment_conf, reasoning = _classify_sentiment(lower)
    urgency, urgency_conf = _classify_urgency(lower)

    return {
        "is_oos": False,
        "intent": intent,
        "intent_confidence": 0.82,
        "sentiment": sentiment,
        "sentiment_confidence": sentiment_conf,
        "sentiment_reasoning": reasoning,
        "urgency": urgency,
        "urgency_confidence": urgency_conf,
        "entities": entities,
    }


def _extract_entities(text: str) -> list[dict[str, str]]:
    entities: list[dict[str, str]] = []
    lower = text.lower()

    for match in re.finditer(r"(?:order|#)\s*#?(\d{3,})\b", text, re.I):
        entities.append({"text": match.group(1), "label": "ORDER_ID"})

    for raw, canonical in STATUS_ALIASES.items():
        if raw in lower:
            entities.append({"text": canonical, "label": "STATUS"})

    window_map = {
        "today": "today",
        "tomorrow": "tomorrow",
        "this week": "this_week",
        "next week": "next_week",
        "overdue": "overdue",
        "late": "overdue",
    }
    for phrase, label in window_map.items():
        if phrase in lower:
            entities.append({"text": label, "label": "DELIVERY_WINDOW"})

    for product in product_lookup.list_products():
        name = str(product.get("name", ""))
        brand = str(product.get("brand", ""))
        if brand and brand.lower() in lower:
            entities.append({"text": brand, "label": "BRAND"})
        if name and name.lower() in lower:
            entities.append({"text": name, "label": "PRODUCT"})

    return _dedupe_entities(entities)


def _dedupe_entities(entities: list[dict[str, str]]) -> list[dict[str, str]]:
    seen = set()
    out = []
    for ent in entities:
        key = (ent["label"], ent["text"].lower())
        if key not in seen:
            seen.add(key)
            out.append(ent)
    return out


def _classify_intent(lower: str) -> str:
    if any(x in lower for x in ["fraud", "hacked", "unauthorized", "without permission", "security breach"]):
        return "complaint"
    if any(x in lower for x in ["cancel", "cancellation"]):
        return "cancel_order"
    if any(x in lower for x in ["refund", "return", "damaged", "wrong item"]):
        return "return_refund"
    if any(x in lower for x in ["track", "where", "arrive", "delivery", "shipping", "package", "order"]):
        return "track_order"
    if any(x in lower for x in ["buy", "product", "item", "price"]):
        return "product_inquiry"
    return "general_inquiry"


def _classify_sentiment(lower: str) -> tuple[str, float, str]:
    if re.search(r"not happy.+but.+(arriv|thanks|satisfied|eventually)", lower):
        return "neutral", 0.88, "Negative phrase is softened by a later resolution/thanks clause."
    if any(x in lower for x in ["frustrated", "unacceptable", "angry", "outrageous", "fraud", "hacked", "without permission", "not happy", "late"]):
        return "negative", 0.84, "Customer uses complaint or risk language."
    if any(x in lower for x in ["thanks", "thank you", "great", "good", "happy", "satisfied"]):
        return "positive", 0.78, "Customer uses positive or appreciative language."
    return "neutral", 0.8, "No strong emotional language detected."


def _classify_urgency(lower: str) -> tuple[str, float]:
    if any(x in lower for x in ["fraud", "hacked", "unauthorized", "without permission", "security breach"]):
        return "critical", 0.9
    if any(x in lower for x in ["immediately", "urgent", "2 weeks", "two weeks", "unacceptable", "frustrated", "late", "delayed"]):
        return "high", 0.82
    return "normal", 0.8


def _local_response(text: str, analysis: dict[str, Any], matched_orders: list[dict]) -> str:
    if analysis.get("is_oos"):
        return (
            "I can only help with ecommerce orders, deliveries, refunds, products, "
            "and account questions. Is there anything about your SHOP9 order I can help with?"
        )

    if analysis.get("escalate"):
        prefix = (
            "I sincerely apologize for this experience. I am escalating this to "
            "senior support immediately."
        )
    elif analysis.get("sentiment") == "negative":
        prefix = "I am sorry this has been frustrating. "
    else:
        prefix = ""

    if matched_orders:
        lines = []
        for order in matched_orders:
            lines.append(
                f"Order #{order.get('order_id')} for {order.get('product_name')} is "
                f"{order.get('status')}. Estimated delivery: {order.get('est_delivery') or 'not available'}. "
                f"Tracking: {order.get('carrier')} {order.get('tracking_id')}."
            )
        return prefix + " ".join(lines)

    intent = analysis.get("intent")
    if intent == "cancel_order":
        return prefix + "I can help with cancellation. Please share the order number so I can look it up."
    if intent == "return_refund":
        return prefix + "I can help with returns or refunds. Please share the order number and what happened."
    if intent == "track_order":
        return prefix + "I can help track that. Please share your order number or product name."
    return prefix + "I can help with that. Please share a little more detail about the order or product."


def latency_ms(start: float) -> int:
    return int((time.time() - start) * 1000)
