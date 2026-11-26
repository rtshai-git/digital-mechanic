"""The customer's fleet file (vehicles.json): vehicles, their engines and check history.

The ML mock does not list vehicles or history (README of the mocks), so the fleet is
read from the same file the mock serves.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Vehicle:
    vehicle_id: str
    garage_no: str | None
    make: str | None
    model: str | None
    vehicle_type: str | None
    engine_model: str
    fuel: str | None
    sessions: list[dict] = field(default_factory=list)   # oldest first, as in the file

    @property
    def name(self) -> str:
        return self.model or self.make or self.vehicle_id

    def session(self, session_id: str) -> dict | None:
        return next((s for s in self.sessions if s["session_id"] == session_id), None)

    def history_until(self, session_id: str) -> list[dict]:
        """Checks up to and including `session_id`, oldest first."""
        out = []
        for s in self.sessions:
            out.append(s)
            if s["session_id"] == session_id:
                return out
        return []

    @property
    def latest(self) -> dict | None:
        return self.sessions[-1] if self.sessions else None

    def summary(self) -> dict:
        last = self.latest or {}
        return {"vehicle_id": self.vehicle_id, "garage_no": self.garage_no, "make": self.make,
                "model": self.model, "vehicle_type": self.vehicle_type, "engine_model": self.engine_model,
                "fuel": self.fuel, "last_session_id": last.get("session_id"),
                "last_status": last.get("status"), "last_checked_at": last.get("checked_at"),
                "last_anomaly_type": last.get("anomaly_type"), "last_anomaly_title": last.get("anomaly_title")}


class Fleet:
    def __init__(self, path: Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.vehicles: dict[str, Vehicle] = {}
        for v in data.get("vehicles", []):
            self.vehicles[v["vehicle_id"]] = Vehicle(
                v["vehicle_id"], v.get("garage_no"), v.get("make"), v.get("model"), v.get("vehicle_type"),
                v["engine_model"], v.get("fuel"),
                sorted(v.get("sessions", []), key=lambda s: s.get("checked_at") or ""))

    def get(self, vehicle_id: str) -> Vehicle | None:
        return self.vehicles.get(vehicle_id)

    def __len__(self) -> int:
        return len(self.vehicles)
