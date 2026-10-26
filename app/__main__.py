"""Start the demo server:  uv run python -m app [--port 8765] [--no-sim]  then open http://localhost:8765"""
import argparse
import os

import uvicorn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-sim", action="store_true", help="don't start MetaDrive until Start simulator is pressed")
    args = ap.parse_args()
    os.environ["INTROSPECT_AUTOSTART"] = "0" if args.no_sim else "1"
    print(f"Introspective Perception demo on http://localhost:{args.port}")
    uvicorn.run("app.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
