"""The home hub: one reply per decision, do-not-disturb kept and respected, our A1 model's number in the reply,
an honest 'unknown' when A1 is down, and the guard on language-model sentences."""
import pytest
from fastapi.testclient import TestClient

import hub.app as app_mod
import hub.reply as reply_mod

STATUS = dict(battery_v=3.997, temp_c=28.2, wifi_rssi_dbm=-83, age_months=24)


@pytest.fixture
def client(monkeypatch):
    calls = []

    def fake_battery(reading):                       # stands in for the A1 server: days fall with visitors
        calls.append(reading)
        return round(90.0 - 2 * reading["rings_per_day"], 1), "test A1", 0.1
    monkeypatch.setattr(app_mod, "battery_days", fake_battery)
    monkeypatch.setattr(reply_mod, "LM", "none")
    c = TestClient(app_mod.app)
    assert c.post("/start", json=dict(team=12, status=STATUS, seconds=300)).json()["battery_ok"]
    c.calls = calls
    return c


def ev(c, action, cause, t=1.0):
    return c.post("/event", json=dict(team=12, t=t, action=action, cause=cause)).json()


def test_every_decision_gets_a_reply_with_our_battery_number(client):
    for a, cause in [("visitor", "gesture:wave"), ("ring", "word:go"), ("message", "word:on"), ("cancel", "word:stop"),
                     ("urgent", "gesture:shake"), ("dnd", "gesture:tilt")]:
        r = ev(client, a, cause)
        assert r["reply"] and r["days_left"] is not None and "Battery: about" in r["reply"]
    assert len(app_mod.STATE["log"]) == 6


def test_visitors_are_counted_and_given_to_the_battery_model(client):
    ev(client, "visitor", "gesture:wave"); ev(client, "ring", "word:go"); r = ev(client, "visitor", "gesture:knock")
    assert app_mod.STATE["visitors"] == 2 and client.calls[-1]["rings_per_day"] == 2
    assert client.calls[-1]["battery_v"] == STATUS["battery_v"]          # today's status goes to A1 unchanged
    assert "Visitor 2 today" in r["reply"] and r["days_left"] == 86.0


def test_do_not_disturb_holds_ring_and_message_but_not_urgent(client):
    on = ev(client, "dnd", "gesture:tilt")
    assert on["dnd"] and not on["notified"] and "ON" in on["reply"]
    ring, msg = ev(client, "ring", "word:go"), ev(client, "message", "gesture:circle")
    assert not ring["notified"] and not msg["notified"] and ring["reply"].startswith("Held")
    urgent = ev(client, "urgent", "gesture:shake")
    assert urgent["notified"] and "even though do not disturb is on" in urgent["reply"]
    off = ev(client, "dnd", "gesture:tilt")
    assert not off["dnd"] and "OFF" in off["reply"]
    assert ev(client, "ring", "word:go")["notified"]
    assert app_mod.STATE["held"] == 2


def test_start_resets_the_day(client):
    ev(client, "dnd", "gesture:tilt"); ev(client, "visitor", "gesture:wave")
    client.post("/start", json=dict(team=12, status=STATUS, seconds=300))
    assert app_mod.STATE["visitors"] == 0 and app_mod.STATE["dnd"] is False and app_mod.STATE["log"] == []


def test_battery_model_down_says_unknown_never_a_guess(monkeypatch):
    monkeypatch.setattr(app_mod, "battery_days", lambda reading: (None, "A1 server not reachable", 1.0))
    monkeypatch.setattr(reply_mod, "LM", "none")
    c = TestClient(app_mod.app)
    assert c.post("/start", json=dict(team=12, status=STATUS, seconds=300)).json()["battery_ok"] is False
    r = ev(c, "ring", "word:go")
    assert r["days_left"] is None and "Battery: unknown" in r["reply"]


@pytest.mark.parametrize("days,want", [(3, "charge it now"), (10, "charge it soon"), (60, "60 days left.")])
def test_battery_warnings(days, want):
    assert want in reply_mod.battery_text(days)


@pytest.mark.parametrize("text,ok", [
    ("Someone is waving at your door.", True),
    ("Visitor 3 is at the door.", True),                 # the only number we gave it
    ("A visitor is at the door, battery 12 days.", False),  # a number it invented
    ("A tall man is at the door.", False),               # describes the visitor
    ("Please open the door for them.", False),            # tells the owner to open
    ("x " * 40, False),                                   # too long
    ("", False)])
def test_language_model_guard(text, ok):
    assert reply_mod._safe(text, visitors=3) is ok


def test_language_model_answer_is_used_only_when_safe(monkeypatch):
    class R:
        def __init__(self, text): self.text = text
        def raise_for_status(self): pass
        def json(self): return {"response": self.text}
    monkeypatch.setattr(reply_mod, "LM", "test-model"); monkeypatch.setattr(reply_mod, "_lm_down_until", 0.0)
    monkeypatch.setattr(reply_mod.requests, "post", lambda *a, **k: R("Someone is waving at your door."))
    text, src, _ = reply_mod.make_reply("visitor", "gesture:wave", 50.0, 1)
    assert src.startswith("language model") and text.endswith("Battery: about 50 days left.")
    monkeypatch.setattr(reply_mod.requests, "post", lambda *a, **k: R("A suspicious man is outside."))
    text, src, _ = reply_mod.make_reply("visitor", "gesture:wave", 50.0, 1)
    assert src == "template" and "suspicious" not in text
