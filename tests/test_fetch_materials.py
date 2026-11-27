"""Organizers' letter 27.11: the task materials are fetched at deployment, not kept in git."""
import importlib.util
import io
import json
import zipfile
from pathlib import Path

spec = importlib.util.spec_from_file_location("fetch_materials", Path(__file__).parent.parent / "scripts" / "fetch_materials.py")
fm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fm)


def _zip(files: dict) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return b.getvalue()


def test_archive_goes_to_manuals_and_mock_data(tmp_path, monkeypatch):
    monkeypatch.setenv("MANUALS_DIR", str(tmp_path / "manuals"))
    monkeypatch.setattr(fm, "MOCK_DATA", tmp_path / "mockdata")
    inner = _zip({"pack/data/vehicles.json": json.dumps({"vehicles": []}), "pack/data/fault_types.json": "{}",
                  "pack/mock_ml/app.py": "code"})
    outer = tmp_path / "materials.zip"
    outer.write_bytes(_zip({"manuals/Руководство.pdf": b"%PDF-1.4", "mock.zip": inner, "__MACOSX/x.pdf": b""}))
    assert fm.main([str(outer)]) == 0
    assert (tmp_path / "manuals" / "Руководство.pdf").read_bytes() == b"%PDF-1.4"
    assert sorted(p.name for p in (tmp_path / "mockdata").iterdir()) == ["fault_types.json", "vehicles.json"]
    assert not (tmp_path / "mockdata" / "app.py").exists()


def test_no_source_is_an_error(monkeypatch):
    monkeypatch.delenv("MATERIALS_URL", raising=False)
    assert fm.main([]) == 2
