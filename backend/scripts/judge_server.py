"""Single Windows worker. Reserve the port before FastAPI starts Sentinel."""
import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import uvicorn

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
os.chdir(base)
data = base / "data"
mode, origin = sys.argv[1:]
if mode not in ("live", "archive", "offline"):
    raise SystemExit("Unknown mode")
sock = socket.socket()
sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
sock.bind(("127.0.0.1", 8000))
local = "http://127.0.0.1:4173"
require_auth = os.environ.get("KESSLER_REQUIRE_AUTH", "0") == "1"
os.environ.update(
    KESSLER_REQUIRE_AUTH="1" if require_auth else "0",
    KESSLER_PUBLIC_ACCESS_MODE="0" if require_auth else "1",
    KESSLER_DISABLE_DOCS="1",
    KESSLER_DISABLE_FORCE_REFRESH="1", KESSLER_SKIP_PRELOAD="0",
    KESSLER_PUBLIC_RATE_LIMIT_PER_MINUTE="180", KESSLER_MAX_REQUEST_BODY_BYTES="1048576",
    KESSLER_OFFLINE_MODE=str(int(mode != "live")),
    KESSLER_CORS_ORIGINS=",".join(dict.fromkeys([origin, local])),
    KESSLER_DEMO_REFERENCE_TIME="2026-12-14T12:29:00Z" if mode == "archive" else "",
    AI_TOTAL_DEADLINE_SECONDS="100", AI_READ_TIMEOUT_SECONDS="95",
    # 2,100 configured objects including Sentinel imports, n*(n-1)/2.
    COLLISION_MAX_PAIRS="2203950", KESSLER_LOW_MEMORY_RAG="1",
    OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
)
if mode == "archive":
    temp = tempfile.TemporaryDirectory(dir=data)
    import shutil
    frozen = Path(temp.name) / "snapshot.db"
    shutil.copyfile(data / "judge-75bafbb28162f599.db", frozen)
    os.environ.update(KESSLER_CACHE_DB_PATH=str(frozen),
                      SENTINEL_DB_PATH=str(frozen.with_name("state.db")), TELEGRAM_BOT_TOKEN="")
from app import config
if (len(config.KESSLER_DEMO_ACCESS_CODE) < 24 or config.AI_BASE_URL != "http://127.0.0.1:11434"
        or config.AI_PROVIDER != "ollama" or config.AI_MODEL_ID != "qwen3:4b-instruct"):
    raise SystemExit("Check local credentials and Ollama configuration")
if mode == "archive":
    from app.services import sentinel_store, satellite_service, collision_service
    with sentinel_store.sentinel_transaction() as db:
        db.executemany("INSERT INTO sentinel_imports(norad,record) VALUES(?,?)",
                       json.loads((data / "judge-imports.json").read_text()))
    satellite_service.load_persisted_cache()
    records = satellite_service.get_all_satellites()[0]
    if collision_service.compute_dataset_id(records) != "75bafbb28162f599":
        raise SystemExit("Archive identity mismatch")
from app.main import app
import subprocess
revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
app.state.revision = revision.stdout.strip() if revision.returncode == 0 else None
import logging
from logging.handlers import RotatingFileHandler
handler = RotatingFileHandler(data / "judge.log", maxBytes=1048576, backupCount=2)
handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
logging.getLogger().handlers[:] = [handler]
logging.getLogger().setLevel(logging.WARNING)
server = uvicorn.Server(uvicorn.Config(app, proxy_headers=False, access_log=False,
    log_level="warning", limit_concurrency=32, timeout_keep_alive=5,
    timeout_graceful_shutdown=110, ws="none"))
stop = data / "judge.stop"
stop.unlink(missing_ok=True)


def control():
    while not stop.exists():
        time.sleep(.4)
    server.should_exit = True


threading.Thread(target=control, daemon=True).start()
server.run(sockets=[sock])
