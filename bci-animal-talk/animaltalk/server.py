"""The two screens of conversation mode, served from this computer.

  /         your screen: four flickering boxes whose labels change with the menu,
            plus the running transcript
  /animal   the animal's screen: big word tiles for a paw, nose or beak

Uses only Python's standard library. By default it can only be reached from
this computer. To put the animal's board on a tablet, start with
`--host 0.0.0.0` and open http://<this computer's address>:8765/animal on the
tablet (only do this on a home network you trust).
"""

import io
import ipaddress
import json
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .words import WORD_BY_KEY

WEB = Path(__file__).parent / "web"
MAX_BODY = 256  # bytes; a press is a few dozen


def wav_bytes(wave: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    wavfile.write(buf, rate, (np.clip(wave, -1, 1) * 32767).astype(np.int16))
    return buf.getvalue()


class Hub:
    """Everything the two pages show. Shared safely between the conversation and the web server."""

    def __init__(self, name: str, tiles: tuple, freqs: list, sounds: dict | None = None, page_audio: bool = True,
                 clickable: bool = False):
        self._lock = threading.Lock()
        self._seq = 0
        self._sound_seq = 0
        self._state = {
            "name": name, "freqs": list(freqs), "title": "", "labels": [""] * len(freqs), "hint": "",
            "waiting": "", "question": None, "page_audio": page_audio, "clickable": clickable,
            "tiles": list(tiles),  # the tiles shown when no question is being asked
            "words": {k: {"key": k, "label": w.label, "symbol": w.symbol, "color": w.color}
                      for k, w in WORD_BY_KEY.items()},
        }
        self._lines = deque(maxlen=12)
        self._sounds = deque(maxlen=8)
        self.wavs = {k: wav_bytes(w, r) for k, (w, r) in (sounds or {}).items()}
        self.on_press = None   # set to the board channel's press(word)
        self.on_click = None   # practice mode: the picker's click(index)

    def update(self, **fields) -> None:
        with self._lock:
            if any(self._state.get(k) != v for k, v in fields.items()):
                self._state.update(fields)
                self._seq += 1

    def line(self, text: str) -> None:
        with self._lock:
            self._lines.append(text)
            self._seq += 1

    def sound(self, word: str, side: str) -> None:
        with self._lock:
            self._sound_seq += 1
            self._sounds.append({"n": self._sound_seq, "word": word, "side": side})
            self._seq += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {**self._state, "seq": self._seq, "transcript": list(self._lines), "sounds": list(self._sounds)}


def _local_name(host: str) -> bool:
    """True for 'localhost' or a plain IP address. Refusing other names blocks a web page
    elsewhere from pretending to be this server (DNS rebinding)."""
    host = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
    host = host.strip("[]")
    if host == "localhost":
        return True
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def make_handler(hub: Hub):
    pages = {"/": (WEB / "human.html").read_bytes(), "/animal": (WEB / "animal.html").read_bytes()}

    class Handler(BaseHTTPRequestHandler):
        server_version = "AnimalTalk"

        def log_message(self, *args) -> None:  # keep the terminal for the transcript
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _trusted(self) -> bool:
            host = self.headers.get("Host", "")
            if not _local_name(host):
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin in (f"http://{host}", f"https://{host}")

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if not _local_name(self.headers.get("Host", "")):
                return self._json(403, {"error": "open this page by its address, not a name"})
            if path in pages:
                return self._send(200, pages[path], "text/html; charset=utf-8")
            if path == "/state":
                return self._json(200, hub.snapshot())
            if path.startswith("/sound/") and path.endswith(".wav"):
                key = path[len("/sound/"):-len(".wav")]
                if key in hub.wavs:  # only words in the vocabulary; never a file path
                    return self._send(200, hub.wavs[key], "audio/wav")
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/press", "/click"):
                return self._json(404, {"error": "not found"})
            if not self._trusted() or not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json(403, {"error": "not allowed"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                return self._json(400, {"error": "bad request"})
            try:
                data = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeDecodeError):
                return self._json(400, {"error": "bad request"})
            if not isinstance(data, dict):
                return self._json(400, {"error": "bad request"})
            if path == "/press":
                word = data.get("word")
                ok = isinstance(word, str) and hub.on_press is not None and bool(hub.on_press(word))
            else:
                index = data.get("index")
                ok = (isinstance(index, int) and not isinstance(index, bool)
                      and hub.on_click is not None and bool(hub.on_click(index)))
            self._json(200 if ok else 400, {"ok": ok})

    return Handler


class Server:
    def __init__(self, hub: Hub, host: str = "127.0.0.1", port: int = 8765):
        self.httpd = ThreadingHTTPServer((host, port), make_handler(hub))
        self.httpd.daemon_threads = True
        self.host, self.port = host, self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> "Server":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
