"""Customer-support pipeline backed by the trained five-model GCP stack."""
from __future__ import annotations

import json
import time
from typing import Any

from model_stack import analyze_message, generate_response, latency_ms
from order_lookup import find_order, list_filtered


def _entity_values(entities: list[dict], *labels: str) -> list[str]:
    wanted = {label.upper() for label in labels}
    seen = []
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        if str(ent.get("label", "")).upper() in wanted:
            text = str(ent.get("text", "")).strip()
            if text and text not in seen:
                seen.append(text)
    return seen


def _find_matching_orders(analysis: dict[str, Any], customer_id: str) -> list[dict]:
    entities = analysis.get("entities", [])
    order_ids = _entity_values(entities, "ORDER_ID")
    products = _entity_values(entities, "PRODUCT", "BRAND")
    statuses = _entity_values(entities, "STATUS")
    windows = _entity_values(entities, "DELIVERY_WINDOW")

    matched_orders: list[dict] = []
    seen_ids: set[int] = set()

    def add(record):
        if isinstance(record, dict):
            oid = record.get("order_id")
            if oid not in seen_ids:
                seen_ids.add(oid)
                matched_orders.append(record)

    for order_id in order_ids:
        add(find_order(customer_id, order_id=order_id))

    if not order_ids and (statuses or windows):
        if products:
            for product_name in products:
                for record in list_filtered(
                    customer_id,
                    statuses=statuses or None,
                    windows=windows or None,
                    product_name=product_name,
                ):
                    add(record)
        else:
            for record in list_filtered(
                customer_id,
                statuses=statuses or None,
                windows=windows or None,
            ):
                add(record)
    elif not order_ids:
        for product_name in products:
            add(find_order(customer_id, product_name=product_name))

    return matched_orders


def run_pipeline(text: str, history: list, customer_id: str) -> dict[str, Any]:
    """Return the existing chat response shape using the trained model stack."""
    started = time.time()
    analysis = analyze_message(text, history, customer_id)

    if analysis.get("is_oos"):
        response = generate_response(text, analysis, [])
        return {
            **analysis,
            "order": None,
            "orders": [],
            "response": response,
            "latency_ms": latency_ms(started),
            "usage": {
                "model_stack": analysis.get("model_stack"),
                "model_source": analysis.get("model_source"),
            },
        }

    matched_orders = _find_matching_orders(analysis, customer_id)
    response = generate_response(text, analysis, matched_orders)

    return {
        **analysis,
        "order": matched_orders[0] if matched_orders else None,
        "orders": matched_orders,
        "response": response,
        "latency_ms": latency_ms(started),
        "usage": {
            "model_stack": analysis.get("model_stack"),
            "model_source": analysis.get("model_source"),
            "orders_matched": len(matched_orders),
            "analysis_json": json.dumps(analysis, ensure_ascii=False),
        },
    }
