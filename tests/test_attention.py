import torch

from pcagent.games.attention_net import StsAttentionNet, encode_batch, encode_state
from pcagent.games.attention_planner import plan_turn_attention
from pcagent.games.sts_model import Card, CombatState, Enemy


def make_state():
    return CombatState(energy=3, hand=[Card("Strike", 1, damage=6), Card("Defend", 1, block=5, needs_target=False)],
                       enemies=[Enemy("goblin", hp=20, intent=10)], player_hp=70)


def test_shapes_and_heads():
    net = StsAttentionNet(d=32, n_heads=4, n_layers=2)
    st = make_state()
    p, c, cm, e, em = encode_state(st)
    v, cl, tl = net(p, c, cm, e, em)
    assert v.shape == (1,) and cl.shape == (1, 10) and tl.shape == (1, 4)
    assert torch.isfinite(cl).all() and torch.isfinite(tl).all()
    # padded card slots are masked out
    assert float(cl[0, 2]) < -1e8


def test_batch_encoding_matches_single():
    net = StsAttentionNet(d=32, n_heads=4, n_layers=2).eval()
    sts = [make_state(), make_state()]
    p, c, cm, e, em = encode_batch(sts)
    p1, c1, cm1, e1, em1 = encode_state(sts[0])
    assert torch.allclose(p[0], p1[0]) and torch.allclose(c[0], c1[0])
    v, _, _ = net(p, c, cm, e, em)
    assert v.shape == (2,)


def test_planner_runs_with_untrained_net():
    net = StsAttentionNet(d=32, n_heads=4, n_layers=2)
    st = CombatState(energy=2, hand=[Card("Strike", 1, damage=6), Card("Strike", 1, damage=6)],
                     enemies=[Enemy("goblin", hp=12, intent=8)])
    plan = plan_turn_attention(st, net, device="cpu", beam=8)
    assert isinstance(plan, list) and len(plan) <= 2
    assert all(0 <= i < 2 for i, _ in plan)
