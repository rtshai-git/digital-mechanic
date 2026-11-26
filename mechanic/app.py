"""Digital Mechanic API service."""
import json

from functools import lru_cache

import httpx
from fastapi import FastAPI, HTTPException

from . import __version__
from .config import load_settings
from .documents import MANUALS, manual_path, manuals_for
from .fleet import Fleet

settings = load_settings()

app = FastAPI(
    title="Цифровой механик",
    version=__version__,
    description="Агент механика автопарка: результат акустической диагностики → объяснение, "
                "процедуры из руководства этого двигателя со ссылкой на страницу PDF, заявка на дефектовку.",
)


async def _probe(client: httpx.AsyncClient, url: str) -> str:
    try:
        r = await client.get(f"{url}/health")
        return "ok" if r.status_code == 200 else f"http {r.status_code}"
    except httpx.HTTPError as e:
        return f"unreachable: {type(e).__name__}"


def _fleet_status() -> dict:
    try:
        data = json.loads(settings.vehicles_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {"status": f"missing: {type(e).__name__}", "path": str(settings.vehicles_path)}
    vehicles = data.get("vehicles", [])
    return {"status": "ok", "vehicles": len(vehicles),
            "sessions": sum(len(v.get("sessions", [])) for v in vehicles)}


def _manuals_status() -> dict:
    missing = [m.filename for m in MANUALS.values() if not manual_path(settings.manuals_dir, m.doc_id).is_file()]
    return {"status": "ok" if not missing else "incomplete", "present": len(MANUALS) - len(missing),
            "missing": missing}


@app.get("/health")
async def health():
    """Liveness and dependencies. Open without login: the reachability guard reads the marker."""
    async with httpx.AsyncClient(timeout=2.0) as client:
        ml = await _probe(client, settings.mock_ml_url)
        toir = await _probe(client, settings.mock_toir_url)
    return {
        "service": "digital-mechanic",
        "version": __version__,
        "ml": ml,
        "toir": toir,
        "fleet": _fleet_status(),
        "manuals": _manuals_status(),
        "index": "ok" if (settings.index_dir / "index.sqlite").is_file() else "missing",
        "llm": {"provider": settings.llm_provider, "model": settings.llm_model,
                "key": bool(settings.llm_api_key)},
    }


@lru_cache(maxsize=1)
def fleet() -> Fleet:
    return Fleet(settings.vehicles_path)


@app.get("/vehicles")
def list_vehicles():
    """The fleet with the status of each vehicle's latest check."""
    return [v.summary() for v in fleet().vehicles.values()]


@app.get("/vehicles/{vehicle_id}")
def get_vehicle(vehicle_id: str):
    v = fleet().get(vehicle_id)
    if v is None:
        raise HTTPException(404, "машина не найдена")
    return {**v.summary(),
            "manuals": [{"doc_id": m.doc_id, "manual": m.manual, "title": m.title} for m in manuals_for(v.engine_model)],
            "sessions": [{k: s.get(k) for k in ("session_id", "checked_at", "status", "anomaly_type",
                                                  "anomaly_title", "anomaly_score", "confidence", "signal_quality")}
                         for s in reversed(v.sessions)]}
