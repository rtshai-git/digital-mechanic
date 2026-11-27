"""Put the task materials where the service and the mocks read them (organizers' letter 27.11).

The manuals (PDF) and the mocks' data (vehicles.json, fault_types.json) are the rights holders'
and are not in the repository. This script takes them from the link in MATERIALS_URL, or from
paths given on the command line, at deployment:

    MATERIALS_URL="https://…" python3 scripts/fetch_materials.py
    python3 scripts/fetch_materials.py ~/Downloads/materials.zip ~/Downloads/manuals/

Each source is a URL or a local path to a .zip, a .pdf, a .json or a folder; several sources are
separated by spaces. A public Yandex Disk link is resolved to its download link. Zips inside zips
are opened too. Where things go:

    *.pdf                              -> $MANUALS_DIR or $DATA_DIR/manuals (default data/manuals/)
    vehicles.json, fault_types.json    -> mock/data/ (the mocks and the service image read them)

Standard library only: runs before anything is installed. Existing files are overwritten.
"""
from __future__ import annotations

import io
import json
import os
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MOCK_DATA = ROOT / "mock" / "data"
MOCK_FILES = {"vehicles.json", "fault_types.json"}


def manuals_dir() -> Path:
    if os.environ.get("MANUALS_DIR"):
        return Path(os.environ["MANUALS_DIR"])
    return Path(os.environ.get("DATA_DIR") or ROOT / "data") / "manuals"


def _download(url: str) -> tuple[str, bytes]:
    host = urllib.parse.urlparse(url).netloc
    if "disk.yandex" in host or host == "yadi.sk":
        api = ("https://cloud-api.yandex.net/v1/disk/public/resources/download?public_key="
               + urllib.parse.quote(url, safe=""))
        with urllib.request.urlopen(api, timeout=60) as r:
            url = json.load(r)["href"]
    req = urllib.request.Request(url, headers={"User-Agent": "digital-mechanic-fetch"})
    with urllib.request.urlopen(req, timeout=600) as r:
        name = Path(urllib.parse.unquote(urllib.parse.urlparse(r.url).path)).name
        cd = r.headers.get("Content-Disposition", "")
        if "filename" in cd:
            name = urllib.parse.unquote(cd.split("filename", 1)[1].split("=", 1)[1].strip(" \"'*;").removeprefix("UTF-8''"))
        return name or "materials.zip", r.read()


class Placer:
    def __init__(self):
        self.manuals, self.mock = manuals_dir(), MOCK_DATA
        self.placed: list[str] = []

    def file(self, name: str, data: bytes) -> None:
        base = Path(name).name
        if base.startswith(".") or "__MACOSX" in name:
            return
        if base.lower().endswith(".zip"):
            self.zip(data)
        elif base.lower().endswith(".pdf"):
            self._write(self.manuals / base, data)
        elif base in MOCK_FILES:
            self._write(self.mock / base, data)

    def zip(self, data: bytes) -> None:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                if not info.is_dir():
                    name = info.filename
                    if not info.flag_bits & 0x800:          # names packed without the UTF-8 flag
                        try:
                            name = name.encode("cp437").decode("cp866")
                        except (UnicodeEncodeError, UnicodeDecodeError):
                            pass
                    self.file(name, z.read(info))

    def _write(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.placed.append(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))

    def source(self, src: str) -> None:
        if src.startswith(("http://", "https://")):
            name, data = _download(src)
            self.file(name, data)
            return
        p = Path(src).expanduser()
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    self.file(str(f), f.read_bytes())
        elif p.is_file():
            self.file(p.name, p.read_bytes())
        else:
            raise SystemExit(f"нет такого файла или папки: {src}")


def main(argv: list[str]) -> int:
    sources = argv or os.environ.get("MATERIALS_URL", "").split()
    if not sources:
        print(__doc__)
        print("Укажите ссылку в MATERIALS_URL или путь к архиву аргументом.", file=sys.stderr)
        return 2
    p = Placer()
    for s in sources:
        p.source(s)
    for f in p.placed:
        print("  ", f)
    pdfs = sum(f.endswith(".pdf") for f in p.placed)
    mocks = {Path(f).name for f in p.placed} & MOCK_FILES
    print(f"PDF: {pdfs}, данные заглушек: {', '.join(sorted(mocks)) or 'нет'}")
    if "vehicles.json" not in mocks and not (MOCK_DATA / "vehicles.json").is_file():
        print("Нет vehicles.json — заглушки и парк без него не поднимутся.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
