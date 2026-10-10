"""Provision with macOS curl, then hand the response to cloudflared locally.

This avoids cloudflared's fixed 15-second provisioning timeout. Cloudflared
still establishes and encrypts the actual tunnel directly with Cloudflare.
No tunnel credentials are printed or stored in the repository.
"""
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    print("Provisioning temporary HTTPS tunnel...", flush=True)
    result = subprocess.run([
        "curl", "-fsS", "--max-time", "60", "--retry", "2", "--retry-all-errors",
        "-H", "Content-Type: application/json", "--data", "{}",
        "https://api.trycloudflare.com/tunnel",
    ], capture_output=True, check=True)
    response = json.loads(result.stdout)
    if not response.get("success"):
        raise RuntimeError("Cloudflare could not provision a temporary tunnel.")
    print("Public backend: https://" + response["result"]["hostname"], flush=True)

    class ProvisioningHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/tunnel":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(result.stdout)))
            self.end_headers()
            self.wfile.write(result.stdout)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), ProvisioningHandler) as bootstrap:
        threading.Thread(target=bootstrap.handle_request, daemon=True).start()
        command = [str(ROOT / ".local-demo/bin/cloudflared"), "tunnel",
                   "--quick-service", f"http://127.0.0.1:{bootstrap.server_port}",
                   "--url", "http://127.0.0.1:8765", "--protocol", "http2",
                   "--edge-ip-version", "4", "--no-autoupdate"]
        raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
