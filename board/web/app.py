"""Web app that runs ON THE BOARD. The PC shows the page:  http://192.168.3.1:8100  over the USB data cable.

The camera is plugged into the BOARD. The "tsr camera" engine (C++, WebSocket on 192.168.3.1:8101) reads it, runs the
whole analysis on the board (DPU) and sends each analysed picture with its results to the page (see src/camrun.hpp).
This app only serves the page and the engine's status.

    ./web.sh              (as root, from the app's folder; starts the engine and this app)
"""
import argparse
from pathlib import Path

from tornado import ioloop, web
from tornado.tcpclient import TCPClient

HERE = Path(__file__).resolve().parent
ARGS = None


class NoCache(web.RequestHandler):
    def set_default_headers(self):
        self.set_header("Cache-Control", "no-store")


class Index(NoCache):
    def get(self):
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.write((HERE / "templates" / "index.html").read_bytes())


class Classes(NoCache):
    def get(self):
        self.set_header("Content-Type", "application/json")
        self.write((HERE / "classes.json").read_bytes())


class Status(NoCache):
    async def get(self):
        try:
            s = await TCPClient().connect(ARGS.host, ARGS.engine, timeout=1)
            s.close()
            up = True
        except Exception:
            up = False
        self.write({"engine": up})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--engine", type=int, default=8101, help="WebSocket port of the tsr camera engine (same address)")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--host", default="192.168.3.1", help="only the USB data cable")
    ARGS = p.parse_args()
    app = web.Application([(r"/", Index), (r"/classes.json", Classes), (r"/status", Status)])
    app.listen(ARGS.port, ARGS.host)
    print(f"web app on http://{ARGS.host}:{ARGS.port}", flush=True)
    ioloop.IOLoop.current().start()
