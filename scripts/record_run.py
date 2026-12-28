"""Run a command through this interpreter, saving UTF-8 output and exit metadata."""
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import os

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

log = Path(sys.argv[1])
log.parent.mkdir(parents=True, exist_ok=True)
started = datetime.now(timezone.utc).isoformat()
with log.open("w", encoding="utf-8") as file:
    process = subprocess.Popen([sys.executable, "-u", *sys.argv[2:]], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    for line in process.stdout:
        file.write(line); file.flush()
        print(line, end="", flush=True)
    code = process.wait()
log.with_suffix(".meta.json").write_text(json.dumps({"started_utc": started,
    "ended_utc": datetime.now(timezone.utc).isoformat(), "command": ["python", *sys.argv[2:]],
    "exit_code": code}, indent=2), encoding="utf-8")
sys.exit(code)
