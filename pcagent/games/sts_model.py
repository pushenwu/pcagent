from __future__ import annotations
from dataclasses import dataclass, field

ENERGY_GAIN_RE = None  # placeholder to keep dataclass ordering simple


@dataclass
class Card:
    name: str
    cost: int
    type: str = "skill"
    damage: int = 0
    hits: int = 1
    block: int = 0
    vuln: int = 0
    weak: int = 0
    strength: int = 0
    draw: int = 0
    energy_gain: int = 0
    aoe: bool = False
    x_cost: bool = False
    exhaust: bool = False
    needs_target: bool = True

    def copy(self) -> "Card":
        return Card(**self.__dict__)


@dataclass
class Enemy:
    name: str
    hp: int
    block: int = 0
    intent: int = 0
    intent_hits: int = 1
    alive: bool = True
    vulnerable: int = 0

    def copy(self) -> "Enemy":
        return Enemy(**self.__dict__)


@dataclass
class CombatState:
    energy: int = 3
    max_energy: int = 3
    hand: list[Card] = field(default_factory=list)
    enemies: list[Enemy] = field(default_factory=list)
    player_hp: int = 80
    player_block: int = 0
    player_vuln: int = 0
    strength: int = 0
    weak: int = 0
    draw_pile: int = 0

    def copy(self) -> "CombatState":
        return CombatState(
            energy=self.energy, max_energy=self.max_energy,
            hand=[c.copy() for c in self.hand],
            enemies=[e.copy() for e in self.enemies],
            player_hp=self.player_hp, player_block=self.player_block,
            player_vuln=self.player_vuln, strength=self.strength,
            weak=self.weak, draw_pile=self.draw_pile,
        )


def card_cost(card: Card, state: CombatState) -> int:
    if card.x_cost:
        return state.energy
    return card.cost


def incoming_damage(state: CombatState) -> int:
    """Damage the player will take this turn if he ends it now."""
    total = 0
    for e in state.enemies:
        if not e.alive or e.intent <= 0:
            continue
        dmg = e.intent
        if state.weak:
            dmg = int(dmg * 0.75)
        dmg *= e.intent_hits
        if state.player_vuln:
            dmg = int(dmg * 1.5)
        total += dmg
    return total


def hp_loss_if_end(state: CombatState) -> int:
    inc = incoming_damage(state)
    return max(0, inc - state.player_block)


def _hit(card: Card, state: CombatState) -> int:
    dmg = card.damage + state.strength
    return max(0, dmg)


def play_card(state: CombatState, hand_index: int, target_index: int = -1) -> CombatState:
    """Return a new state with the card played. No draw-pile simulation."""
    st = state.copy()
    card = st.hand.pop(hand_index)
    cost = card_cost(card, state)
    st.energy = max(0, st.energy - cost)

    targets = [t for t, e in enumerate(st.enemies) if e.alive]
    if card.aoe:
        targets = list(targets)
    elif target_index >= 0 and target_index < len(st.enemies) and st.enemies[target_index].alive:
        targets = [target_index]
    elif card.needs_target and targets:
        targets = [targets[0]]
    else:
        targets = []

    if card.damage > 0:
        per_hit = _hit(card, st)
        for t in targets:
            e = st.enemies[t]
            times = 1 if card.x_cost else card.hits
            for _ in range(times):
                dmg = per_hit
                if e.hp > 0 and e.vulnerable > 0:
                    dmg = int(dmg * 1.5)
                absorbed = min(e.block, dmg)
                e.block -= absorbed
                e.hp -= dmg - absorbed
                if e.hp <= 0:
                    e.hp = 0
                    e.alive = False
                    break
        if card.vuln:
            for t in targets:
                e = st.enemies[t]
                if e.alive:
                    e.vulnerable += card.vuln
    if card.block:
        st.player_block += card.block
    if card.vuln and card.damage == 0:
        for t in targets:
            e = st.enemies[t]
            if e.alive:
                e.vulnerable += card.vuln
    if card.weak:
        for t in targets:
            e = st.enemies[t]
            if e.alive:
                e.intent = int(e.intent * 0.75)
    if card.strength:
        st.strength += card.strength
    if card.energy_gain:
        st.energy += card.energy_gain
    if card.draw:
        st.draw_pile = max(0, st.draw_pile - card.draw)
    return st
