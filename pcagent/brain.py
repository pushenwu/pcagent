from __future__ import annotations
import json
import re

import requests

from .config import Config

SYSTEM = """You are the control brain of a computer-use agent. You cannot see images directly.
Each step you receive:
1. TASK: what the user wants.
2. SCREEN: OCR of the current screen. Every item looks like "text"@(cx,cy), where (cx,cy) is the centre pixel of that text on the screen; items on one line are separated by " | ", top to bottom.
3. HISTORY: the last actions you took and what changed.

You reply with ONE JSON object and nothing else:
{
  "thought": "one or two sentences of reasoning",
  "actions": [ ... ],
  "done": false,
  "answer": ""
}

Allowed action objects (types, fields):
- {"type":"click","x":123,"y":456}            left click at a screen coordinate
- {"type":"dblclick","x":..,"y":..}           double-click
- {"type":"rightclick","x":..,"y":..}         right click
- {"type":"move","x":..,"y":..}               move the pointer
- {"type":"drag","x1":..,"y1":..,"x2":..,"y2":..}
- {"type":"scroll","amount":-3}               negative scrolls down, positive up
- {"type":"type","text":"hello"}              type text (supports Chinese)
- {"type":"key","name":"enter"}               enter, esc, tab, space, backspace, arrows, f1..f12
- {"type":"hotkey","keys":["ctrl","s"]}
- {"type":"wait","ms":800}
- {"type":"open","name":"notepad"}            launch a program from Start menu search

Rules:
- Only use coordinates that appear in SCREEN (use the item's centre) or that are obviously derivable (e.g. centre of the screen).
- Prefer clicking the middle of a button's text.
- Give at most 6 actions per step; stop the list at the point where the screen will change.
- Set "done": true when the task is finished or when you cannot proceed; put the result in "answer".
- If something failed (the screen did not change as expected), try a different approach instead of repeating the same action.
- Never invent text that is not on screen.
"""


class BrainError(RuntimeError):
    pass


class Brain:
    def __init__(self, cfg: Config | None = None, timeout: int = 90):
        self.cfg = cfg or Config.load()
        self.timeout = timeout
        self.base = str(self.cfg.get("model_base_url", "")).rstrip("/")
        self.model = str(self.cfg.get("model_name", ""))
        self.key = self.cfg.api_key
        if not self.base or not self.model or not self.key:
            raise BrainError("模型配置缺失：需要 ANTHROPIC_BASE_URL / ANTHROPIC_MODEL / ANTHROPIC_API_KEY")

    def chat(self, system: str, user: str, max_tokens: int = 2500) -> str:
        url = self.base + "/v1/messages"
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        r = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        if r.status_code >= 400:
            raise BrainError(f"model http {r.status_code}: {r.text[:300]}")
        data = r.json()
        parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        return "\n".join(parts).strip()

    def plan(self, task: str, observation: str, history: list[str], extra: str = "", max_actions: int = 6) -> dict:
        user = f"TASK: {task}\n\nSCREEN (OCR, top->bottom):\n{observation}\n\nHISTORY:\n" + ("\n".join(history) if history else "(none)")
        if extra:
            user += "\n\nEXTRA INSTRUCTIONS:\n" + extra
        user += f"\n\nReply with the JSON object only. At most {max_actions} actions."
        last: Exception | None = None
        for attempt, budget in enumerate((2500, 4000)):
            text = self.chat(SYSTEM, user, max_tokens=budget)
            try:
                return parse_reply(text)
            except BrainError as e:
                last = e
                user += "\n\n(The previous reply was empty, invalid or truncated JSON. Reply again with a compact JSON object only, thought under 40 words.)"
        raise last  # type: ignore[misc]


def parse_reply(text: str) -> dict:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1:
        raise BrainError(f"no JSON in model reply: {text[:200]}")
    try:
        obj = json.loads(s[start:end + 1])
    except json.JSONDecodeError as e:
        raise BrainError(f"bad JSON from model: {e}; raw={text[:300]}")
    obj.setdefault("actions", [])
    obj.setdefault("done", False)
    obj.setdefault("answer", "")
    obj.setdefault("thought", "")
    return obj
