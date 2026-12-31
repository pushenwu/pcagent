from __future__ import annotations
import torch

from .attention_net import MAX_CARDS, MAX_ENEMIES, encode_batch, encode_state
from .sts_model import CombatState, card_cost


def hand_len(state: CombatState) -> int:
    return min(len(state.hand), MAX_CARDS)


def card_action_mask(state: CombatState) -> list[bool]:
    """True = the choice is legal. Last entry is the END-TURN action."""
    n = hand_len(state)
    has_enemy = any(e.alive for e in state.enemies)
    mask = []
    for i in range(n):
        c = state.hand[i]
        ok = card_cost(c, state) <= state.energy and (c.aoe or not c.needs_target or has_enemy)
        mask.append(bool(ok))
    mask.append(True)
    return mask


def target_mask(state: CombatState) -> list[bool]:
    m = [e.alive for e in state.enemies[:MAX_ENEMIES]]
    return m + [False] * (MAX_ENEMIES - len(m))


def _logits_for_row(card_logits, end_logit, state, device):
    n = hand_len(state)
    logits = torch.cat([card_logits[:n], end_logit.view(1)])
    mask = torch.tensor(card_action_mask(state), dtype=torch.bool, device=device)
    return logits.masked_fill(~mask, -1e9)


@torch.no_grad()
def act(net, state: CombatState, device: str = "cpu", deterministic: bool = False):
    """Sample an action. Returns (action, target, logp, value, entropy)."""
    p, c, cm, e, em = encode_state(state, device=device)
    v, cl, tl, el = net.forward_full(p, c, cm, e, em)
    n = hand_len(state)
    logits = _logits_for_row(cl[0], el[0], state, device)
    lp = torch.log_softmax(logits, -1)
    a = int(lp.argmax()) if deterministic else int(torch.multinomial(lp.exp(), 1))
    logp = float(lp[a])
    ent = float(-(lp.exp() * lp).sum())
    target = -1
    if a < n and state.hand[a].needs_target and not state.hand[a].aoe:
        tmask = torch.tensor(target_mask(state), dtype=torch.bool, device=device)
        tlp = torch.log_softmax(tl[0].masked_fill(~tmask, -1e9), -1)
        t = int(tlp.argmax()) if deterministic else int(torch.multinomial(tlp.exp(), 1))
        logp += float(tlp[t])
        ent += float(-(tlp.exp() * tlp).sum())
        target = t
    return a, target, logp, float(v.item()), ent


def evaluate_actions(net, states, actions, targets, vf_mask, device: str = "cpu"):
    """Recompute log-probs / entropy / values for PPO updates."""
    p, c, cm, e, em = encode_batch(states, device=device)
    v, cl, tl, el = net.forward_full(p, c, cm, e, em)
    b = len(states)
    logps = torch.zeros(b, device=device)
    ents = torch.zeros(b, device=device)
    for i, st in enumerate(states):
        if not vf_mask[i]:
            continue
        n = hand_len(st)
        logits = _logits_for_row(cl[i], el[i], st, device)
        lp = torch.log_softmax(logits, -1)
        a = int(actions[i])
        logps[i] += lp[a]
        probs = lp.exp()
        ents[i] += -(probs * lp).sum()
        if a < n and st.hand[a].needs_target and not st.hand[a].aoe:
            tmask = torch.tensor(target_mask(st), dtype=torch.bool, device=device)
            tlp = torch.log_softmax(tl[i].masked_fill(~tmask, -1e9), -1)
            logps[i] += tlp[int(targets[i])]
            tp = tlp.exp()
            ents[i] += -(tp * tlp).sum()
    return logps, ents, v
