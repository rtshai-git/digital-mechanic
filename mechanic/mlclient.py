"""Client of the customer's ML service: POST {MOCK_ML_URL}/diagnose (TZ v6, section 5)."""
from __future__ import annotations

import httpx

FIELDS = ("vehicle_id", "session_id", "status", "anomaly_type", "anomaly_title", "anomaly_score",
          "confidence", "signal_quality", "description", "model_version")


class MLError(Exception):
    """The service did not give a result: unknown pair (404), bad request (422/400), down."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


async def diagnose(base_url: str, vehicle_id: str, session_id: str, *, timeout: float = 15.0) -> dict:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(f"{base_url}/diagnose", json={"vehicle_id": vehicle_id, "session_id": session_id})
    except httpx.HTTPError as e:
        raise MLError(f"ML-сервис недоступен: {type(e).__name__}") from e
    if r.status_code == 404:
        raise MLError("ML-сервис не знает эту машину или проверку", 404)
    if r.status_code != 200:
        raise MLError(f"ML-сервис ответил {r.status_code}", r.status_code)
    data = r.json()
    missing = [f for f in ("status", "signal_quality") if f not in data]
    if missing:
        raise MLError(f"ответ ML-сервиса без полей {missing}", r.status_code)
    # Only the contract fields go further; anything else the service adds is dropped.
    return {k: data.get(k) for k in FIELDS}
