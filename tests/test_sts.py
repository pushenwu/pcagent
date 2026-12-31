from pcagent.games.sts_model import Card, CombatState, Enemy
from pcagent.games.sts_planner import plan_turn, evaluate
from pcagent.games.sts_ocr import parse_state
from pcagent.ocr import Item


def strike():
    return Card(name="Strike", cost=1, type="attack", damage=6)


def defend():
    return Card(name="Defend", cost=1, type="skill", block=5, damage=0, needs_target=False)


def test_lethal_prefers_full_kill():
    st = CombatState(energy=2, hand=[strike(), strike()], enemies=[Enemy("goblin", hp=12, intent=10)])
    plan = plan_turn(st)
    assert len(plan) == 2 and all(t == 0 for _, t in plan)


def test_block_beats_greedy_damage():
    st = CombatState(energy=3, hand=[strike(), strike(), strike(), defend()],
                     enemies=[Enemy("goblin", hp=24, intent=10)])
    plan = plan_turn(st)
    names = [st.hand[i].name for i, _ in plan]
    assert "Defend" in names and len(plan) == 3


def test_no_energy_no_plan():
    st = CombatState(energy=0, hand=[strike()], enemies=[Enemy("goblin", hp=20, intent=5)])
    assert plan_turn(st) == []


def test_vulnerable_amplifies():
    st = CombatState(energy=1, hand=[Card(name="Bash", cost=1, damage=8, vuln=2)], enemies=[Enemy("a", hp=50)])
    from pcagent.games.sts_model import play_card
    s2 = play_card(st, 0, 0)
    assert s2.enemies[0].hp == 42 and s2.enemies[0].vulnerable == 2
    st2 = CombatState(energy=1, hand=[strike()], enemies=[Enemy("a", hp=50, vulnerable=2)])
    assert play_card(st2, 0, 0).enemies[0].hp == 41


def test_parse_state_from_ocr():
    items = [
        Item("Strike", 0.9, 600, 900, 660, 930),
        Item("Defend", 0.9, 700, 900, 760, 930),
        Item("3/3", 0.9, 60, 900, 100, 930),
        Item("80/80", 0.9, 40, 70, 120, 100),
        Item("48/48", 0.9, 900, 700, 960, 730),
        Item("结束回合", 0.9, 1500, 950, 1600, 980),
    ]
    p = parse_state(items, (1920, 1080))
    assert p.state.energy == 3 and [c.name for c in p.state.hand] == ["Strike", "Defend"]
    assert p.state.player_hp == 80 and p.state.enemies[0].hp == 48
    assert len(p.anchors.enemies) == 1 and p.anchors.end_turn is not None
    assert len(p.anchors.hand) == 2
