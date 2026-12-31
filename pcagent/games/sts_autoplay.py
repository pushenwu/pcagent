"""Autonomous, LLM-free Slay the Spire player.

Every decision is local and fast: Windows OCR (~0.15 s) on the game window,
then either the beam-search combat planner or a small rule set for the
overworld (map nodes, rewards, rest sites, events)."""
from __future__ import annotations

import re
import time

import cv2
import numpy as np

from .. import input as inp
from ..ocr import find_text, ocr_image
from ..screen import capture_window
from .sts_controller import StsController
from .sts_ocr import parse_state

REST_HP_FRACTION = 0.65
SCORE_KEYS = ("金币", "药水", "遗物", "将一张卡牌", "加入你的牌组", "获得", "开启", "宝箱")
ADVANCE_WORDS = ("前进", "继续", "跳过奖励", "跳过", "离开", "结束", "返回")


def map_nodes(bgr: np.ndarray) -> list[tuple[int, int]]:
    """Dark icon blobs inside the parchment map, bottom-most first."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    x0, x1 = int(w * 0.16), int(w * 0.80)
    y0, y1 = int(h * 0.06), int(h * 0.95)
    sub = gray[y0:y1, x0:x1]
    _, th = cv2.threshold(sub, 120, 255, cv2.THRESH_BINARY_INV)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = []
    for c in cnts:
        x, y, ww, hh = cv2.boundingRect(c)
        if 20 < ww < 80 and 20 < hh < 80 and 0.4 < ww / hh < 2.5 and ww * hh > 200:
            pts.append((x + x0 + ww // 2, y + y0 + hh // 2))
    pts.sort(key=lambda p: -p[1])
    return pts


class AutoPlayer:
    def __init__(self, window: str = "Slay the Spire", dry_run: bool = False, verbose: bool = True):
        self.window = window
        self.dry_run = dry_run
        self.verbose = verbose
        self.combat = StsController(window=window, dry_run=dry_run, verbose=False)
        self.last_state = None
        self.map_tries = 0

    def log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    def _ensure_focus(self):
        import win32gui

        from ..screen import find_window

        w = find_window(self.window)
        if w and win32gui.GetForegroundWindow() != w["hwnd"]:
            inp.focus_window(self.window)
            time.sleep(0.25)

    def observe(self):
        self._ensure_focus()
        img, rect = capture_window(self.window)
        items = ocr_image(img)
        text = "".join(it.text for it in items)
        return img, rect, items, text

    def click(self, rect, x, y, label=""):
        self.log(f"   click {label} @({x},{y})")
        if not self.dry_run:
            inp.click(rect.left + x, rect.top + y)
            time.sleep(0.25)

    @staticmethod
    def classify(text: str, items, img) -> str:
        if any(m in text for m in ("你死了", "你已经通关", "游戏结束", "失败！", "失败!")) or "胜利" in text and "得分" in text:
            return "game_over"
        if "知道了" in text:
            return "tip"
        if "结束回合" in text or "End Turn" in text:
            parsed = parse_state(items, img.size)
            if parsed.state.hand or parsed.state.enemies:
                return "combat"
        if "选择一张牌" in text or "选择一张卡牌" in text or "选择卡牌" in text:
            return "card_reward"
        if "图例" in text or ("不明" in text and "商人" in text and "精英" in text):
            return "map"
        if "休息" in text and "升级" in text:
            return "rest"
        if "前进" in text or "继续" in text or "跳过奖励" in text:
            return "proceed"
        return "other"

    # -- overworld actions ------------------------------------------------
    def do_card_reward(self, img, rect, items) -> bool:
        from . import sts_cards

        scored = []
        for it in items:
            if it.cy < img.height * 0.15:
                continue
            card = sts_cards.lookup(it.text)
            if card is None:
                continue
            val = (card.damage * card.hits + card.block * 0.9 + card.vuln * 2 + card.weak * 1.5
                   + card.strength * 2.5 + card.draw * 1.5 + card.energy_gain * 2) / max(1, card.cost)
            if card.type == "power":
                val *= 1.3
            scored.append((val, card, it))
        if scored:
            scored.sort(key=lambda s: s[0], reverse=True)
            v, card, it = scored[0]
            self.log(f"   card reward -> {card.name} ({v:.1f})")
            self.click(rect, it.cx, it.cy, card.name)
            return True
        hit = find_text(items, "跳过")
        if hit:
            self.click(rect, hit[0].cx, hit[0].cy, "跳过")
            return True
        return False

    def do_proceed(self, img, rect, items) -> bool:
        for it in items:
            t = it.text.strip()
            if len(t) > 12 or t.endswith("。") or "：" in t:
                continue
            if any(k in t for k in SCORE_KEYS) and "跳过" not in t:
                self.click(rect, it.cx, it.cy, t)
                return True
        for word in ("前进", "继续", "跳过奖励", "跳过"):
            hit = find_text(items, word)
            if hit:
                self.click(rect, hit[0].cx, hit[0].cy, word)
                return True
        return False

    def do_rest(self, img, rect, items, text) -> bool:
        m = re.search(r"(\d{1,3})\s*/\s*(\d{1,3})", text)
        hp = int(m.group(1)) / max(1, int(m.group(2))) if m else 1.0
        want = "休息" if hp < REST_HP_FRACTION else "升级"
        hit = find_text(items, want)
        if hit:
            self.log(f"   rest hp={hp:.0%} -> {want}")
            self.click(rect, hit[0].cx, hit[0].cy, want)
            return True
        return False

    def do_map(self, img, rect, items) -> bool:
        bgr = np.array(img)[:, :, ::-1]
        nodes = map_nodes(bgr)
        self.log(f"   map: {len(nodes)} node candidates")
        for x, y in nodes:
            self.click(rect, x, y, f"node({x},{y})")
            time.sleep(0.3)
            _img, _r, _it, text2 = self.observe()
            if "图例" not in text2:
                return True
        return False

    def do_other(self, img, rect, items, text) -> bool:
        """Unknown screen (event / Neow / boss relic / shop): click the first
        plausible button, preferring advance words and short button-like text."""
        for word in ADVANCE_WORDS:
            hit = find_text(items, word)
            if hit:
                self.click(rect, hit[0].cx, hit[0].cy, word)
                return True
        bracketed = [it for it in items if it.text.strip().startswith(("[", "【"))]
        if bracketed:
            pick = sorted(bracketed, key=lambda i: i.cy)[0]
            self.click(rect, pick.cx, pick.cy, pick.text[:14])
            return True
        cands = []
        for it in items:
            t = it.text.strip()
            if 2 <= len(t) <= 14 and not t.endswith("。") and "：" not in t and "％" not in t:
                if it.cy > img.height * 0.15 and not re.fullmatch(r"[\d/\s]+", t):
                    cands.append(it)
        if cands:
            pick = sorted(cands, key=lambda i: -i.cy)[0]   # bottom-most button-like text
            self.click(rect, pick.cx, pick.cy, pick.text)
            return True
        self.click(rect, img.width // 2, int(img.height * 0.62), "center")
        return True

    # -- main loop --------------------------------------------------------
    def step(self) -> str:
        img, rect, items, text = self.observe()
        state = self.classify(text, items, img)
        if state == "other":
            time.sleep(0.35)
            img, rect, items, text = self.observe()
            state = self.classify(text, items, img)
        if state != self.last_state:
            self.log(f"[{time.strftime('%H:%M:%S')}] state={state} ocr={len(items)}")
            self.last_state = state
        if state == "game_over":
            self.log("game over screen reached")
            return "done"
        if state == "tip":
            hit = find_text(items, "知道了")
            if hit:
                self.click(rect, hit[0].cx, hit[0].cy, "知道了")
            return "act"
        if state == "combat":
            if self.combat.play_turn() == "stuck":
                time.sleep(0.5)
            return "act"
        if state == "card_reward":
            self.do_card_reward(img, rect, items)
            return "act"
        if state == "rest":
            self.do_rest(img, rect, items, text)
            return "act"
        if state == "map":
            self.do_map(img, rect, items)
            return "act"
        if state == "proceed":
            self.do_proceed(img, rect, items)
            return "act"
        self.do_other(img, rect, items, text)
        return "act"

    def run(self, max_steps: int = 5000):
        for _ in range(max_steps):
            if inp.stop_requested():
                self.log("stopped by F8")
                return "stopped"
            try:
                if self.step() == "done":
                    return "done"
            except Exception as e:  # noqa: BLE001
                self.log("step error:", repr(e))
                time.sleep(0.5)
        return "max_steps"
