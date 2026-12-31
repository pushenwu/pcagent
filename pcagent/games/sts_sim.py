from __future__ import annotations
import random
from dataclasses import dataclass, field

from . import sts_cards
from .sts_model import Card, CombatState, Enemy, card_cost, play_card

STARTER = ["Strike"] * 5 + ["Defend"] * 4 + ["Bash"]


@dataclass
class Fight:
    state: CombatState
    draw: list[Card] = field(default_factory=list)
    discard: list[Card] = field(default_factory=list)
    turn: int = 1
    max_hp: int = 80
    log: list[str] = field(default_factory=list)


def _pool() -> list[Card]:
    db = sts_cards.load()
    out = []
    for c in db.values():
        if c.type == "power":
            continue
        if c.cost < 0 or c.cost > 3:
            continue
        if c.damage or c.block or c.vuln or c.weak:
            out.append(c.copy())
    return out


def make_deck(rng: random.Random, n: int = 15) -> list[Card]:
    pool = _pool()
    deck = [sts_cards.lookup(nm) for nm in STARTER]
    while len(deck) < n:
        deck.append(rng.choice(pool).copy())
    return deck


def _enemy_intent(e: Enemy, rng: random.Random) -> None:
    e.block = 0
    roll = rng.random()
    if roll < 0.12:
        e.intent = 0
        e.block = rng.randint(4, 8)
    elif roll < 0.22:
        e.intent = 0
        e.block = 0
    else:
        e.intent = rng.randint(5, 16)
        e.intent_hits = 1 if rng.random() < 0.85 else 2


def make_fight(rng: random.Random, deck: list[Card] | None = None, n_enemies: int | None = None,
               player_hp: int = 80, enemy_scale: float = 1.0) -> Fight:
    deck = deck or make_deck(rng)
    draw = [c.copy() for c in deck]
    rng.shuffle(draw)
    n = n_enemies or rng.choice([1, 2, 2, 3])
    enemies = []
    for i in range(n):
        hp = int((rng.randint(18, 46) if n > 1 else rng.randint(26, 60)) * enemy_scale)
        e = Enemy(name=f"enemy{i + 1}", hp=hp)
        _enemy_intent(e, rng)
        enemies.append(e)
    st = CombatState(energy=3, max_energy=3, hand=[], enemies=enemies, player_hp=player_hp, player_block=0)
    fight = Fight(state=st, draw=draw, turn=1, max_hp=player_hp)
    _draw(fight, 5)
    return fight


def _draw(fight: Fight, n: int) -> None:
    for _ in range(n):
        if not fight.draw:
            if not fight.discard:
                break
            fight.draw = fight.discard
            fight.discard = []
            random.shuffle(fight.draw)
        fight.state.hand.append(fight.draw.pop())


def play(fight: Fight, idx: int, target: int) -> None:
    card = fight.state.hand[idx]
    fight.state = play_card(fight.state, idx, target)
    fight.discard.append(card)


def end_turn(fight: Fight, rng: random.Random) -> None:
    st = fight.state
    fight.discard.extend(st.hand)
    st.hand = []
    for e in st.enemies:
        if not e.alive or e.intent <= 0:
            continue
        dmg = e.intent * e.intent_hits
        if e.hp > 0 and getattr(e, "weak", 0):
            dmg = int(dmg * 0.75)
        dmg = max(0, dmg - st.player_block)
        st.player_hp -= dmg
    st.player_block = 0
    if st.player_hp <= 0:
        fight.state = st
        return
    for e in st.enemies:
        if e.alive:
            e.vulnerable = max(0, e.vulnerable - 1)
            _enemy_intent(e, rng)
    fight.turn += 1
    st.energy = st.max_energy
    _draw(fight, 5)


def done(fight: Fight) -> bool:
    return fight.state.player_hp <= 0 or all(not e.alive for e in fight.state.enemies)


def result(fight: Fight) -> float:
    """Terminal value: remaining HP fraction (0..1) on a win, -1 on a loss."""
    if fight.state.player_hp <= 0:
        return -1.0
    return max(0.0, fight.state.player_hp / fight.max_hp)


def legal_actions(state: CombatState) -> list[tuple[int, int]]:
    acts = []
    for i, c in enumerate(state.hand):
        if card_cost(c, state) > state.energy:
            continue
        if c.aoe or not c.needs_target:
            acts.append((i, -1))
        else:
            for t, e in enumerate(state.enemies):
                if e.alive:
                    acts.append((i, t))
    return acts
