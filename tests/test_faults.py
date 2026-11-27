import json
from pathlib import Path

import pytest

from mechanic import faults
from mechanic.documents import ENGINE_MANUALS, MANUALS

CODES = [f"F{i:02d}" for i in range(1, 15)]


@pytest.mark.parametrize("engine", list(ENGINE_MANUALS))
def test_matrix_complete_and_own_manuals_only(engine):
    own = set(ENGINE_MANUALS[engine])
    for code in CODES:
        c = faults.cell(engine, code)
        assert c is not None, (engine, code)
        for p in c.get("pages", []) + c.get("stop", []):
            assert p["doc"] in own, (engine, code, p)
            assert 1 <= p["page"] <= MANUALS[p["doc"]].pages
        assert c["instruction"] == bool(c.get("pages")), (engine, code)


def test_every_code_has_a_class():
    assert all(faults.fault_class(c) in {"A", "B", "C"} for c in CODES)


def test_no_instruction_cases_in_customer_data():
    checks = Path("data/checks.json")
    if not checks.is_file():
        pytest.skip("customer data not present")
    rows = json.loads(checks.read_text(encoding="utf-8"))
    miss = {(r["vehicle_id"], r["anomaly_type"]) for r in rows
            if r["status"] == "anomaly" and not faults.has_instruction(r["engine"], r["anomaly_type"])}
    assert miss == {("P854BT78", "F14"), ("T801PO178", "F11"), ("M260EH47", "F13"), ("K354KC98", "F12"),
                    ("Y652CK98", "F08"), ("C808CM178", "F09"), ("C933KX98", "F09")}


def test_status_names_the_fault_not_its_code():
    # #41: «смотрю справку по F02…» showed the code to the mechanic
    from mechanic.agent import _status_text
    from mechanic.llm import ToolCall
    t = _status_text(ToolCall(id="1", name="fault_reference", args={"code": "F02"}))
    assert "F02" not in t and "низкое давление масла" in t
    assert "F99" not in _status_text(ToolCall(id="2", name="fault_reference", args={"code": "F99"}))
