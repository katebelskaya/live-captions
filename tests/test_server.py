"""A10: the caption page, the WebSocket feed and the export routes."""

from __future__ import annotations

from fastapi.testclient import TestClient

from live_captions.server import CaptionHub, create_app
from live_captions.types import CaptionUpdate, CommittedWord, Word


def cw(text: str, start: float, utterance: int = 0) -> CommittedWord:
    return CommittedWord(
        text, start, start + 0.3, shown_at=start + 1, committed_at=start + 2, language="en", utterance=utterance
    )


def update(seq: int, committed=(), partial=(), final=False) -> CaptionUpdate:
    return CaptionUpdate(
        seq=seq,
        time=float(seq),
        committed=tuple(committed),
        partial=tuple(Word(t, 9.0, 9.2) for t in partial),
        language="en",
        final=final,
    )


def receive_caption(ws) -> dict:
    while True:
        message = ws.receive_json()
        if message["type"] == "caption":
            return message


def test_page_has_the_controls_and_assets():
    client = TestClient(create_app(CaptionHub(source="test")))
    page = client.get("/")
    assert page.status_code == 200
    for element_id in ["captions", "committed", "partial", "bigger", "smaller", "theme", "partials", "status"]:
        assert f'id="{element_id}"' in page.text
    assert "/static/style.css" in page.text
    assert "/static/app.js" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/healthz").json() == {"ok": True}


def test_websocket_sends_state_on_connect_then_each_update_in_order():
    hub = CaptionHub(source="test")
    hub.publish(update(1, committed=[cw("Hello", 0.0)], partial=["there"]))
    with TestClient(create_app(hub)) as client, client.websocket_connect("/ws") as ws:
        state = receive_caption(ws)
        assert state["committed"] == "Hello"
        assert state["partial"] == "there"
        assert state["seq"] == 1
        hub.publish(update(2, committed=[cw("there,", 1.0)], partial=["my"]))
        hub.publish(update(3, partial=["my", "friends"]))
        hub.publish(update(4, committed=[cw("my", 2.0), cw("friends.", 2.5)], final=True))
        received = [receive_caption(ws) for _ in range(3)]
    assert [m["seq"] for m in received] == [2, 3, 4]
    assert received[0]["new_committed"] == "there,"
    assert received[1]["partial"] == "my friends"
    assert received[2]["committed"] == "Hello there, my friends."
    assert received[2]["final"] is True
    assert received[2]["partial"] == ""


def test_committed_tail_is_cut_at_a_word_boundary():
    hub = CaptionHub(source="test", tail_chars=400)
    words = [cw(f"word{i:03d}", float(i)) for i in range(150)]
    hub.publish(update(1, committed=words))
    message = hub.caption_message()
    full = " ".join(w.text for w in words)
    assert len(message["committed"]) <= 400
    assert full.endswith(message["committed"])
    assert message["committed"].startswith("word")


def test_export_routes_return_the_transcript_so_far():
    hub = CaptionHub(source="test")
    hub.publish(update(1, committed=[cw("Hello", 0.0), cw("everyone.", 0.4)], final=True))
    hub.publish(update(2, committed=[cw("Witamy.", 3.0, utterance=1)], final=True))
    client = TestClient(create_app(hub))
    srt = client.get("/captions.srt")
    assert srt.status_code == 200
    assert "00:00:00,000 --> " in srt.text
    assert "Hello everyone." in srt.text
    vtt = client.get("/captions.vtt")
    assert vtt.text.startswith("WEBVTT")
    assert "Witamy." in vtt.text
    assert client.get("/transcript.txt").text == "Hello everyone.\nWitamy.\n"


def test_status_messages_reach_clients():
    hub = CaptionHub(source="file")
    with TestClient(create_app(hub)) as client, client.websocket_connect("/ws") as ws:
        receive_caption(ws)
        hub.set_status("stopped")
        message = ws.receive_json()
    assert message == {"type": "status", "state": "stopped", "source": "file"}
