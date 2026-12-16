"""FastAPI ASGI application for the SLO-aware hybrid LLM gateway."""

from slo_llm_gateway.api.app import app, create_app

__all__ = ["app", "create_app"]
