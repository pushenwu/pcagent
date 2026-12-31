from __future__ import annotations

from .sts_model import Card, CombatState, card_cost, hp_loss_if_end, play_card


def _remaining_hp(st: CombatState) -> int:
    return sum(e.hp for e in st.enemies if e.alive)


def evaluate(st: CombatState) -> float:
    alive = [e for e in st.enemies if e.alive]
    if not alive:
        return 1000.0
    loss = hp_loss_if_end(st)
    return -loss * 3.0 - _remaining_hp(st) * 0.55 + st.energy * 0.02


def _next_states(st: CombatState):
    for i, card in enumerate(st.hand):
        if card_cost(card, st) > st.energy:
            continue
        if card.damage <= 0 and not (card.block or card.vuln or card.weak or card.strength or card.energy_gain):
            continue  # powers/draw-only cards are not modelled
        if card.aoe or not card.needs_target:
            yield play_card(st, i, -1), (i, -1)
        else:
            for t, e in enumerate(st.enemies):
                if e.alive:
                    yield play_card(st, i, t), (i, t)


def plan_turn(state: CombatState, beam: int = 64, max_depth: int | None = None) -> list[tuple[int, int]]:
    """Beam-search the best card play order for this turn.

    Returns [(hand_index, target_index), ...]; target_index is -1 for non-target cards.
    """
    if not state.enemies:
        return []
    max_depth = max_depth or len(state.hand)
    best_score = evaluate(state)
    best_path: list[tuple[int, int]] = []
    frontier: list[tuple[CombatState, list[tuple[int, int]]]] = [(state, [])]
    for _ in range(max_depth):
        candidates: list[tuple[float, CombatState, list[tuple[int, int]]]] = []
        for st, path in frontier:
            for nxt, action in _next_states(st):
                npath = path + [action]
                sc = evaluate(nxt)
                candidates.append((sc, nxt, npath))
                if sc > best_score:
                    best_score, best_path = sc, npath
        if not candidates:
            break
        candidates.sort(key=lambda c: c[0], reverse=True)
        # de-duplicate identical board outcomes
        seen = set()
        frontier = []
        for sc, st, path in candidates:
            key = (st.energy, tuple((e.hp, e.block, e.alive, e.vulnerable) for e in st.enemies), st.player_block)
            if key in seen:
                continue
            seen.add(key)
            frontier.append((st, path))
            if len(frontier) >= beam:
                break
    return best_path


def describe_plan(state: CombatState, plan: list[tuple[int, int]]) -> list[str]:
    out = []
    for idx, t in plan:
        card = state.hand[idx] if idx < len(state.hand) else None
        if card is None:
            continue
        tgt = state.enemies[t].name if 0 <= t < len(state.enemies) else "无目标"
        out.append(f"{card.name} -> {tgt}")
    return out
