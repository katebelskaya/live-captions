"""The caption display: a FastAPI app with a WebSocket feed, a static page, and transcript exports."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import threading
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from live_captions.captions import build_cues, to_srt, to_vtt, transcript_text
from live_captions.types import CaptionUpdate, CommittedWord

STATIC_DIR = Path(__file__).parent / "static"


def _tail(text: str, chars: int) -> str:
    """The last `chars` characters of `text`, starting at a word boundary."""
    if len(text) <= chars:
        return text
    cut = text[-chars:]
    if text[-chars - 1] == " ":
        return cut
    space = cut.find(" ")
    return cut[space + 1 :] if space >= 0 else cut


class CaptionHub:
    """Holds the caption state and fans updates out to WebSocket clients.

    `publish` and `set_status` may be called from any thread (the engine runs in its own); messages are handed
    to the server's event loop with `call_soon_threadsafe`.
    """

    def __init__(self, *, source: str = "file", tail_chars: int = 400) -> None:
        self.source = source
        self.tail_chars = tail_chars
        self.state = "listening"
        self.words: list[CommittedWord] = []
        self._lock = threading.Lock()
        self._text = ""
        self._partial = ""
        self._new_committed = ""
        self._language: str | None = None
        self._final = False
        self._seq = 0
        self._subscribers: set[asyncio.Queue] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def publish(self, update: CaptionUpdate) -> None:
        with self._lock:
            new = " ".join(w.text for w in update.committed)
            if new:
                self._text = f"{self._text} {new}" if self._text else new
            self.words.extend(update.committed)
            self._new_committed = new
            self._partial = " ".join(w.text for w in update.partial)
            self._language = update.language
            self._final = update.final
            self._seq = update.seq
            message = self._caption_message()
        self._broadcast(message)

    def set_status(self, state: str) -> None:
        with self._lock:
            self.state = state
            message = self._status_message()
        self._broadcast(message)

    def caption_message(self) -> dict:
        with self._lock:
            return self._caption_message()

    def _caption_message(self) -> dict:
        return {
            "type": "caption",
            "seq": self._seq,
            "committed": _tail(self._text, self.tail_chars),
            "partial": self._partial,
            "new_committed": self._new_committed,
            "language": self._language,
            "final": self._final,
        }

    def _status_message(self) -> dict:
        return {"type": "status", "state": self.state, "source": self.source}

    def srt(self) -> str:
        with self._lock:
            words = list(self.words)
        return to_srt(build_cues(words))

    def vtt(self) -> str:
        with self._lock:
            words = list(self.words)
        return to_vtt(build_cues(words))

    def text(self) -> str:
        with self._lock:
            words = list(self.words)
        return transcript_text(words)

    def subscribe(self) -> tuple[asyncio.Queue, list[dict]]:
        """Register a client (call from the event loop); returns its queue and the current state to send."""
        self._loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subscribers.add(queue)
            snapshot = [self._status_message(), self._caption_message()]
        return queue, snapshot

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard(queue)

    def _broadcast(self, message: dict) -> None:
        loop = self._loop
        with self._lock:
            queues = list(self._subscribers)
        if loop is None or loop.is_closed():
            return
        for queue in queues:
            with contextlib.suppress(RuntimeError):  # the loop closed in between
                loop.call_soon_threadsafe(queue.put_nowait, message)


def create_app(hub: CaptionHub) -> FastAPI:
    app = FastAPI(title="live-captions", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.get("/captions.srt")
    def srt() -> PlainTextResponse:
        return PlainTextResponse(hub.srt(), media_type="application/x-subrip; charset=utf-8")

    @app.get("/captions.vtt")
    def vtt() -> PlainTextResponse:
        return PlainTextResponse(hub.vtt(), media_type="text/vtt; charset=utf-8")

    @app.get("/transcript.txt")
    def txt() -> PlainTextResponse:
        return PlainTextResponse(hub.text(), media_type="text/plain; charset=utf-8")

    @app.websocket("/ws")
    async def feed(websocket: WebSocket) -> None:
        await websocket.accept()
        queue, snapshot = hub.subscribe()

        async def pump() -> None:
            for message in snapshot:
                await websocket.send_json(message)
            while True:
                await websocket.send_json(await queue.get())

        sender = asyncio.create_task(pump())
        try:
            while True:  # the page sends nothing; this only notices when it leaves
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            sender.cancel()
            hub.unsubscribe(queue)

    return app


class BackgroundServer:
    """uvicorn in a daemon thread, on a given port or a free one (port=0)."""

    def __init__(self, app: FastAPI, host: str = "127.0.0.1", port: int = 0) -> None:
        import uvicorn

        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((host, port))
        self.host = host
        self.port = self._socket.getsockname()[1]
        config = uvicorn.Config(app, log_level="warning", lifespan="off", ws_ping_interval=20)
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [self._socket]}, daemon=True)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, timeout: float = 10.0) -> BackgroundServer:
        self._thread.start()
        deadline = time.monotonic() + timeout
        while not self._server.started:
            if time.monotonic() > deadline or not self._thread.is_alive():
                raise RuntimeError("the caption server did not start")
            time.sleep(0.02)
        return self

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)
        self._socket.close()

    def __enter__(self) -> BackgroundServer:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()
