"""Compare the PPO-trained attention policy against the hand-crafted heuristic planner."""
from __future__ import annotations
import copy
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from pcagent.games import sts_sim
from pcagent.games.attention_net import StsAttentionNet
from pcagent.games.attention_planner import plan_turn_attention
from pcagent.games.sts_planner import plan_turn
from pcagent.games.sts_rl import act, hand_len


def play_greedy(fight, net, device, rng):
    while not sts_sim.done(fight) and fight.turn < 30:
        st = fight.state
        a, tgt, _, _, _ = act(net, st, device, deterministic=True)
        if a == hand_len(st):
            sts_sim.end_turn(fight, rng)
        else:
            sts_sim.play(fight, a, tgt if tgt >= 0 else -1)
    return sts_sim.result(fight)


def play_planner(fight, planner, rng):
    while not sts_sim.done(fight) and fight.turn < 30:
        for _ in range(16):
            if sts_sim.done(fight):
                break
            plan = planner(fight.state)
            if not plan:
                break
            i, t = plan[0]
            if i >= len(fight.state.hand):
                break
            sts_sim.play(fight, i, t)
        if sts_sim.done(fight):
            break
        sts_sim.end_turn(fight, rng)
    return sts_sim.result(fight)


def main(episodes=100, seed=777, beam=24, ckpt="pcagent/games/attention_ppo.pt"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = StsAttentionNet().to(device)
    net.load_state_dict(torch.load(str(ROOT / ckpt), map_location=device), strict=False)
    net.eval()
    fights = [sts_sim.make_fight(random.Random(seed + i)) for i in range(episodes)]
    variants = {
        "heuristic": lambda f, r: play_planner(f, lambda s: plan_turn(s, beam=beam), r),
        "ppo_greedy": lambda f, r: play_greedy(f, net, device, r),
        "ppo_beam": lambda f, r: play_planner(f, lambda s: plan_turn_attention(s, net, device, beam=beam), r),
        "ppo_beam+heur": lambda f, r: play_planner(f, lambda s: plan_turn_attention(s, net, device, beam=beam, heur_weight=1.0), r),
    }
    for name, fn in variants.items():
        wins, tot = 0, 0.0
        for k, f in enumerate(fights):
            r = fn(copy.deepcopy(f), random.Random(seed * 31 + k))
            tot += r
            wins += r > 0
        print(f"{name:16s} win={wins / episodes:.3f} ret={tot / episodes:.3f}", flush=True)


if __name__ == "__main__":
    main()
