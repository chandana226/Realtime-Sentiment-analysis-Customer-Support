"""Pipeline tests for the GCP model-stack replacement."""
from pipeline import run_pipeline


def test_pipeline_uses_model_stack_fallback_for_order_tracking():
    result = run_pipeline("Where is my order 201?", [], "C001")

    assert result["model_stack"] == "Qwen2.5+Phi3.5+Gemma3+Mistral7B+GLiNER"
    assert result["model_source"] == "local-fallback"
    assert result["intent"] == "track_order"
    assert result["order"]["order_id"] == 201
    assert "Nike Air Max 270" in result["response"]


def test_pipeline_escalates_critical_account_issue():
    result = run_pipeline("Someone accessed my account without permission", [], "C001")

    assert result["sentiment"] == "negative"
    assert result["urgency"] == "critical"
    assert result["escalate"] is True
    assert result["order"] is None


def test_pipeline_oos_skips_order_lookup():
    result = run_pipeline("What is the weather today?", [], "C001")

    assert result["is_oos"] is True
    assert result["orders"] == []
    assert "ecommerce orders" in result["response"]
