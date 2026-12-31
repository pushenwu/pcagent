"""Compare heuristic vs attention-guided search (and blended) on the same simulated fights."""
from __future__ import annotations
import copy
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from pcagent.games import sts_sim
from pcagent.games.attention_planner import load_model, plan_turn_attention
from pcagent.games.sts_planner import plan_turn


def play_out(fight, planner, rng):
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


def main(episodes=60, seed=999, beam=24):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_model(str(ROOT / "pcagent" / "games" / "attention.pt"), device=device)
    fights = [sts_sim.make_fight(random.Random(seed + i)) for i in range(episodes)]
    variants = {
        "heuristic": lambda s: plan_turn(s, beam=beam),
        "attention(hw=0)": lambda s: plan_turn_attention(s, net, device, beam=beam, heur_weight=0.0),
        "attention(hw=0.3)": lambda s: plan_turn_attention(s, net, device, beam=beam, heur_weight=0.3),
        "attention(hw=1)": lambda s: plan_turn_attention(s, net, device, beam=beam, heur_weight=1.0),
    }
    out = {}
    for name, planner in variants.items():
        wins, tot = 0, 0.0
        for f in fights:
            ff = copy.deepcopy(f)
            r = play_out(ff, planner, random.Random(seed + 1))
            tot += r
            wins += r > 0
        out[name] = {"win_rate": round(wins / episodes, 3), "mean_return": round(tot / episodes, 3)}
        print(name, out[name], flush=True)
    return out


if __name__ == "__main__":
    main()
