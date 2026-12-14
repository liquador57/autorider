"""Open http://127.0.0.1:8080 while run_live.py is running.

  .venv\Scripts\python.exe run_dashboard.py
"""
import socket
import sys

from config import load
from dashboard.app import create_app
from dashboard.snapshots import start_autosave

PORT = 8080

if __name__ == "__main__":
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            print(f"Dashboard already running at http://127.0.0.1:{PORT}")
            sys.exit(0)
    s = load()
    start_autosave(s)          # save entry + exit charts of every finished trade (data/shots)
    create_app(s).run(host="127.0.0.1", port=PORT, debug=False)
