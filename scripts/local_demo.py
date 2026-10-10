"""Start, inspect, or stop this project's temporary Mac backend and tunnel."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / ".local-demo"
PID_FILE = STATE / "processes.json"
PORT = 8765


def alive(pid: int, marker: str) -> bool:
    result = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True)
    return result.returncode == 0 and marker in result.stdout


def main() -> None:
    action = sys.argv[1] if len(sys.argv) > 1 else "status"
    processes = json.loads(PID_FILE.read_text()) if PID_FILE.exists() else {}
    if action in {"stop", "status"}:
        for name, info in processes.items():
            running = alive(info["pid"], info["marker"])
            if action == "stop" and running:
                os.killpg(info["pid"], signal.SIGTERM)
            print(f"{name}: {'stopped' if action == 'stop' else 'running' if running else 'not running'}")
        return
    if action != "start":
        raise SystemExit("Usage: .venv/bin/python scripts/local_demo.py start|status|stop")
    tunnel_binary = STATE / "bin" / "cloudflared"
    if not tunnel_binary.exists():
        raise SystemExit("Download the official cloudflared binary into .local-demo/bin first.")
    (STATE / "data").mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "DATA_ROOT": str(STATE / "data"),
        "MODEL_ROOT": str(ROOT / "models"),
        "PYTHONUNBUFFERED": "1",
        "GODEBUG": "netdns=cgo",
        "CORS_ORIGINS": "https://ncai-video-intelligence-old.vercel.app,http://localhost:3000,http://127.0.0.1:3000",
    })
    commands = {
        "backend": [str(ROOT / ".venv/bin/python"), "-m", "uvicorn", "api.server:app",
                    "--host", "127.0.0.1", "--port", str(PORT), "--workers", "1"],
        "tunnel": [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/quick_tunnel.py")],
    }
    try:
        for name, command in commands.items():
            if name in processes and alive(processes[name]["pid"], processes[name]["marker"]):
                continue
            with (STATE / f"{name}.log").open("w") as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            marker = "uvicorn api.server:app" if name == "backend" else str(ROOT / "scripts/quick_tunnel.py")
            processes[name] = {"pid": child.pid, "marker": marker}
        if "awake" not in processes or not alive(processes["awake"]["pid"], processes["awake"]["marker"]):
            awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(processes["backend"]["pid"])],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
            processes["awake"] = {"pid": awake.pid, "marker": f"caffeinate -i -w {processes['backend']['pid']}"}
    finally:
        PID_FILE.write_text(json.dumps(processes, indent=2) + "\n")
    print(f"Backend: http://127.0.0.1:{PORT}")
    print(f"Tunnel URL will appear in {STATE / 'tunnel.log'}")
    print("Only demo uploads are served. Idle sleep is prevented while the backend runs.")


if __name__ == "__main__":
    main()
