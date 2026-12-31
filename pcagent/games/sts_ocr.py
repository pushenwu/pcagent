from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Iterable

from ..ocr import Item
from . import sts_cards
from .sts_model import Card, CombatState, Enemy

FRAC = re.compile(r"^(\d{1,3})\s*/\s*(\d{1,3})$")
END_TURN_WORDS = ["结束回合", "End Turn", "Turn end", "结束你的回合"]


@dataclass
class Anchors:
    hand: list[tuple[int, int]] = field(default_factory=list)
    enemies: list[tuple[int, int]] = field(default_factory=list)
    enemy_hp: list[tuple[int, int]] = field(default_factory=list)
    end_turn: tuple[int, int] | None = None


@dataclass
class Parsed:
    state: CombatState
    anchors: Anchors
    warnings: list[str] = field(default_factory=list)


INTENT_MULTI = re.compile(r"^(\d{1,2})\s*[xX×*]\s*(\d)$")


def detect_intents(img, anchors: Anchors, state: CombatState) -> None:
    """Read the small intent number above each enemy (upscaled crop + OCR)."""
    from ..ocr import ocr_image

    for i, (hx, hy) in enumerate(anchors.enemy_hp):
        if i >= len(state.enemies):
            break
        crop = img.crop((hx - 160, hy - 330, hx + 160, hy - 60)).resize((640, 540))
        best = None
        for it in ocr_image(crop):
            t = it.text.strip()
            m = INTENT_MULTI.match(t)
            if m:
                best = (int(m.group(1)), int(m.group(2)))
                break
            if t.isdigit() and int(t) <= 99:
                best = (int(t), 1)
        if best:
            state.enemies[i].intent, state.enemies[i].intent_hits = best


def _num(text: str) -> int | None:
    m = re.search(r"\d+", text.replace(",", ""))
    return int(m.group()) if m else None


def parse_state(items: Iterable[Item], size: tuple[int, int], player_hp: int | None = None) -> Parsed:
    items = list(items)
    w, h = size
    anchors = Anchors()
    warnings: list[str] = []
    state = CombatState()

    hand_cards: list[Card] = []
    for it in sorted(items, key=lambda i: i.cx):
        if it.cy < h * 0.68:
            continue
        card = sts_cards.lookup(it.text)
        if card is not None and it.cx > w * 0.16:
            hand_cards.append(card)
            anchors.hand.append((it.cx, it.cy))
    state.hand = hand_cards
    if not hand_cards:
        warnings.append("no hand cards recognised from OCR")

    enemy_hp: list[Item] = []
    energy_seen = False
    for it in items:
        t = it.text.strip()
        if any(word.lower() in t.lower() for word in END_TURN_WORDS):
            anchors.end_turn = (it.cx, it.cy)
            continue
        m = FRAC.match(t)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if b <= 0:
            continue
        if it.cy < h * 0.12:                       # top status bar: player HP
            state.player_hp = a
        elif it.cx < w * 0.16 and it.cy > h * 0.7:  # bottom-left energy orb
            state.energy, state.max_energy = a, b
            energy_seen = True
        elif it.cx < w * 0.35:                      # bottom-left: player HP in combat
            state.player_hp = a
        elif it.cy > h * 0.25:                      # enemy health text (middle band)
            enemy_hp.append(it)

    for it in sorted(enemy_hp, key=lambda i: i.cx):
        state.enemies.append(Enemy(name=f"enemy{len(state.enemies) + 1}", hp=int(FRAC.match(it.text.strip()).group(1))))
        anchors.enemies.append((it.cx, it.cy - 55))
        anchors.enemy_hp.append((it.cx, it.cy))

    if not state.enemies:
        warnings.append("no enemy HP found")
    if not energy_seen and hand_cards:
        warnings.append("energy not detected, default 3")
        state.energy = 3
    if player_hp is not None:
        state.player_hp = player_hp
    return Parsed(state=state, anchors=anchors, warnings=warnings)
