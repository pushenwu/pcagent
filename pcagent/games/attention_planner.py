from __future__ import annotations
import torch

from .attention_net import StsAttentionNet, encode_batch, encode_state
from .sts_model import CombatState
from .sts_planner import _next_states, evaluate as heuristic_evaluate


def load_model(path: str, device: str = "cpu") -> StsAttentionNet:
    net = StsAttentionNet()
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    net.to(device)
    net.eval()
    return net


@torch.no_grad()
def values(states: list[CombatState], net: StsAttentionNet, device: str = "cpu", batch: int = 256) -> list[float]:
    out: list[float] = []
    for i in range(0, len(states), batch):
        p, c, cm, e, em = encode_batch(states[i:i + batch], device=device)
        v, _, _ = net(p, c, cm, e, em)
        out.extend(v.cpu().tolist())
    return out


@torch.no_grad()
def policy_scores(state: CombatState, net: StsAttentionNet, device: str = "cpu"):
    """Return (value, card_probs, target_probs) for the current hand."""
    p, c, cm, e, em = encode_state(state, device=device)
    v, cl, tl = net(p, c, cm, e, em)
    return float(v.item()), torch.softmax(cl[0], -1).cpu().numpy(), torch.softmax(tl[0], -1).cpu().numpy()


def plan_turn_attention(state: CombatState, net: StsAttentionNet, device: str = "cpu",
                        beam: int = 32, max_depth: int | None = None,
                        heur_weight: float = 0.0) -> list[tuple[int, int]]:
    """Beam search over play sequences, leaf evaluation by the attention value net.

    heur_weight > 0 blends the hand-crafted heuristic score into the leaf value
    (both normalised to the same rough scale) as a safety net.
    """
    if not state.enemies:
        return []
    max_depth = max_depth or len(state.hand)

    def score(st: CombatState, v: float) -> float:
        return v * 100.0 + heur_weight * heuristic_evaluate(st)

    frontier: list[tuple[CombatState, list[tuple[int, int]]]] = [(state, [])]
    best_v = score(state, values([state], net, device)[0])
    best_path: list[tuple[int, int]] = []
    for _ in range(max_depth):
        cands: list[tuple[CombatState, list[tuple[int, int]]]] = []
        for st, path in frontier:
            for nxt, act in _next_states(st):
                cands.append((nxt, path + [act]))
        if not cands:
            break
        vs = values([c[0] for c in cands], net, device)
        vs = [score(c[0], v) for c, v in zip(cands, vs)]
        scored = sorted(zip(vs, range(len(cands))), key=lambda x: x[0], reverse=True)
        if scored[0][0] > best_v:
            best_v = scored[0][0]
            best_path = cands[scored[0][1]][1]
        seen = set()
        frontier = []
        for v, idx in scored:
            st, path = cands[idx]
            key = (st.energy, tuple((e.hp, e.block, e.alive, e.vulnerable) for e in st.enemies), st.player_block)
            if key in seen:
                continue
            seen.add(key)
            frontier.append((st, path))
            if len(frontier) >= beam:
                break
    return best_path


def attention_plan_fn(net: StsAttentionNet, device: str = "cpu", heur_weight: float = 0.0):
    return lambda st: plan_turn_attention(st, net, device, heur_weight=heur_weight)


def greedy_policy_plan_fn(net: StsAttentionNet, device: str = "cpu"):
    """One-step plan straight from the trained policy head ([] = end turn)."""
    from .sts_rl import act, hand_len

    def plan(st: CombatState):
        a, tgt, _, _, _ = act(net, st, device, deterministic=True)
        if a == hand_len(st):
            return []
        return [(a, tgt if tgt >= 0 else -1)]

    return plan
