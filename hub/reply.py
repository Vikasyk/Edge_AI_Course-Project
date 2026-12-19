"""
hub/reply.py -- the short reply for the owner: a small language model if one is running, else a template.

The language model runs OFFLINE on your laptop with Ollama (https://ollama.com):
    ollama pull qwen2.5:0.5b        (about 400 MB, once)
Ollama then serves it at http://localhost:11434. Nothing leaves the laptop.

TEAM 12 (Parallax) changes:
  * The template is the main path (we run without Ollama): it says WHAT happened in plain words
    (from the board's cause, e.g. "gesture:wave" -> "waved at the door"), today's visitor count,
    the do-not-disturb state, and the battery from OUR Assignment 1 model, with a clear warning
    when it is low and an honest "unknown" when the model cannot be reached.
  * A language-model reply is only used if it passes a guard (_safe): one sentence, short, no numbers
    other than the ones we gave it, nothing about who the visitor is (gender, age, looks), no
    promises or instructions to open the door. Anything else falls back to the template.
"""
import os
import re
import time

import requests

LM = os.environ.get("HUB_LM", "qwen2.5:0.5b")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")

TIMEOUT_S = float(os.environ.get("HUB_LM_TIMEOUT", "5"))   # past this, the template answers instead
BACKOFF_S = 60          # after the language model fails or times out, use the template for this long,
_lm_down_until = 0.0    # so one slow model cannot make every later reply wait

# what the board saw, in the owner's words
CAUSE_WORDS = {
    "gesture:wave": "waved at the door", "gesture:knock": "knocked", "gesture:circle": "drew a circle",
    "gesture:shake": "shook the doorbell", "gesture:tilt": "the doorbell was tilted",
    "word:go": 'said "go"', "word:on": 'said "on"', "word:stop": 'said "stop"', "word:off": 'said "off"',
}

TEMPLATES = {
    "visitor": "Someone is at the door ({cause}). Visitor {visitors} today.",
    "ring": "A visitor asked you to come to the door ({cause}).",
    "message": "A visitor wants to leave a message ({cause}).",
    "cancel": "The visitor cancelled ({cause}); nothing to do.",
    "urgent": "URGENT: a visitor needs you at the door now ({cause}).",
    "urgent_dnd": "URGENT: a visitor needs you at the door now ({cause}). This gets through even though do not disturb is on.",
    "dnd_on": "Do not disturb is ON: rings and messages are held, urgent visitors still get through.",
    "dnd_off": "Do not disturb is OFF: you will be notified again.",
    "held": "Held (do not disturb): a visitor {what} at the door ({cause}). You can check it later.",
}

PROMPT = ("You are a smart doorbell talking to the owner of the house. Write ONE short, friendly sentence "
          "(at most 20 words) about this event. Event: {action} (the visitor {cause}). "
          "Visitors today: {visitors}. Do not mention the battery. Do not describe the visitor. "
          "Do not invent anything else.")

_BANNED = re.compile(r"\b(man|woman|boy|girl|male|female|old|young|tall|short|stranger|suspicious|dangerous|police|"
                     r"open the door|unlock|let (him|her|them) in|i will|i'll)\b", re.I)


def battery_text(days_left):
    if days_left is None:
        return "Battery: unknown (the battery model did not answer)."
    if days_left < 7:
        return f"Battery: about {days_left:.0f} days left. Please charge it now."
    if days_left < 14:
        return f"Battery: about {days_left:.0f} days left. Please charge it soon."
    return f"Battery: about {days_left:.0f} days left."


def _safe(text, visitors):
    """Accept a language-model sentence only if it is short, has no numbers we did not give it,
    and says nothing about who the visitor is or what to do with the door."""
    if not text or len(text) > 160 or len(text.split()) > 25 or text.count(".") > 2:
        return False
    if any(int(n) != visitors for n in re.findall(r"\d+", text)):
        return False
    return not _BANNED.search(text)


def make_reply(action, cause, days_left, visitors, key=None, dnd=False):
    """Returns (reply, source, milliseconds). `key` picks the template (defaults to the action)."""
    t0 = time.perf_counter()
    global _lm_down_until
    said = CAUSE_WORDS.get(cause, cause or "detected")
    key = key or ("urgent_dnd" if action == "urgent" and dnd else action)
    battery = battery_text(days_left)
    if LM.lower() != "none" and key not in ("dnd_on", "dnd_off", "held") and time.monotonic() >= _lm_down_until:
        try:
            r = requests.post(f"{OLLAMA}/api/generate", timeout=TIMEOUT_S, json=dict(
                model=LM, prompt=PROMPT.format(action=action, cause=said, visitors=visitors),
                stream=False, options=dict(num_predict=40, temperature=0.3)))
            r.raise_for_status()
            text = r.json().get("response", "").strip().split("\n")[0]
            if _safe(text, visitors):       # the battery is always added by us, never by the model
                return f"{text} {battery}", f"language model {LM}", round((time.perf_counter() - t0) * 1000, 1)
        except Exception:
            _lm_down_until = time.monotonic() + BACKOFF_S
    what = {"ring": "rang", "message": "wanted to leave a message"}.get(action, action)
    text = TEMPLATES.get(key, "Event: {what}.").format(cause=said, visitors=visitors, what=what)
    return f"{text} {battery}", "template", round((time.perf_counter() - t0) * 1000, 1)
