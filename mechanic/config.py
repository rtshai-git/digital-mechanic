"""Deployment settings, read from environment variables (see .env.example)."""
import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Local runs without Docker: KEY=VALUE lines of .env, never overriding the environment."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # Customer services (TZ v6, F6): swap mocks for production by changing these.
    mock_ml_url: str = field(default_factory=lambda: _env("MOCK_ML_URL", "http://127.0.0.1:8001").rstrip("/"))
    mock_toir_url: str = field(default_factory=lambda: _env("MOCK_TOIR_URL", "http://127.0.0.1:8002").rstrip("/"))

    # Customer data: fleet file and the six PDF manuals.
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "data")))
    vehicles_path: Path = field(default_factory=lambda: Path(_env("VEHICLES_PATH", "")))
    manuals_dir: Path = field(default_factory=lambda: Path(_env("MANUALS_DIR", "")))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", "")))
    # Own history: chats, messages, drafts, tickets (the TOiR mock forgets them on restart).
    store_path: Path = field(default_factory=lambda: Path(_env("STORE_PATH", "")))

    # Model layer (R-6): provider, model, address and key are deployment settings.
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "anthropic"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", ""))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", ""))

    # R-15: agent | pipeline. R-16: the stand's admin page switches mode and model; these
    # values are what the stand starts with after a restart.
    agent_mode: str = field(default_factory=lambda: _env("AGENT_MODE", "agent"))
    # R-16: password of /admin, separate from the stand login (R-11). Empty: /admin is closed.
    admin_password: str = field(default_factory=lambda: _env("ADMIN_PASSWORD", ""))
    # R-11: HTTP Basic on everything but /health. On by default; STAND_AUTH=off is the
    # switch for the pitch. On without STAND_PASSWORD the stand refuses to serve (503).
    stand_auth: bool = field(default_factory=lambda: _env("STAND_AUTH", "on").lower() not in ("off", "0", "false", "no"))
    stand_user: str = field(default_factory=lambda: _env("STAND_USER", "jury"))
    stand_password: str = field(default_factory=lambda: _env("STAND_PASSWORD", ""))

    def __post_init__(self):
        # Paths not set explicitly live under DATA_DIR.
        if not str(self.vehicles_path) or str(self.vehicles_path) == ".":
            object.__setattr__(self, "vehicles_path", _find_vehicles(self.data_dir))
        if not str(self.manuals_dir) or str(self.manuals_dir) == ".":
            object.__setattr__(self, "manuals_dir", self.data_dir / "manuals")
        if not str(self.index_dir) or str(self.index_dir) == ".":
            object.__setattr__(self, "index_dir", self.data_dir / "index")
        if not str(self.store_path) or str(self.store_path) == ".":
            object.__setattr__(self, "store_path", self.data_dir / "store" / "mechanic.sqlite")


# The mocks' data is not in git (organizers' letter 27.11): scripts/fetch_materials.py puts it in mock/data.
REPO_MOCK_VEHICLES = Path(__file__).resolve().parent.parent / "mock" / "data" / "vehicles.json"


def _find_vehicles(data_dir: Path) -> Path:
    """The fleet file the mocks serve: an archive unpacked into data/mock/<archive>/data/,
    else the copy in the repository's mock/data/."""
    found = sorted(data_dir.glob("mock/*/data/vehicles.json"))
    if found:
        return found[-1]
    return REPO_MOCK_VEHICLES if REPO_MOCK_VEHICLES.is_file() else data_dir / "vehicles.json"


def load_settings() -> Settings:
    return Settings()
