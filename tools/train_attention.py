"""Collect heuristic self-play data on the simulator and train the attention policy/value net."""
from __future__ import annotations
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pcagent.games import sts_sim
from pcagent.games.attention_net import MAX_CARDS, MAX_ENEMIES, StsAttentionNet, encode_batch
from pcagent.games.sts_planner import plan_turn
from pcagent.games.sts_ocr import parse_state


def collect(episodes: int, seed: int, beam: int = 24, verbose: bool = True, player_hp: int = 80, enemy_scale: float = 1.0):
    rng = random.Random(seed)
    data = []
    for ep in range(episodes):
        f = sts_sim.make_fight(rng, player_hp=player_hp, enemy_scale=enemy_scale)
        recs = []
        while not sts_sim.done(f) and f.turn < 30:
            for _ in range(16):
                if sts_sim.done(f):
                    break
                plan = plan_turn(f.state, beam=beam)
                if not plan:
                    break
                idx, tgt = plan[0]
                if idx >= len(f.state.hand):
                    break
                recs.append((copy.deepcopy(f.state), idx, tgt))
                sts_sim.play(f, idx, tgt)
            if sts_sim.done(f):
                break
            sts_sim.end_turn(f, rng)
        ret = sts_sim.result(f)
        for s, i, t in recs:
            data.append((s, i, t, ret))
        if verbose and (ep + 1) % 20 == 0:
            print(f"  episode {ep + 1}/{episodes}: records={len(data)} win={ret > 0}", flush=True)
    return data


def collate(data, device="cpu"):
    states = [d[0] for d in data]
    p, c, cm, e, em = encode_batch(states, device=device)
    idx = torch.tensor([min(d[1], MAX_CARDS - 1) for d in data], device=device, dtype=torch.long)
    tgt = torch.tensor([d[2] if 0 <= d[2] < MAX_ENEMIES else -1 for d in data], device=device, dtype=torch.long)
    ret = torch.tensor([d[3] for d in data], device=device, dtype=torch.float32)
    return p, c, cm, e, em, idx, tgt, ret


def train(data, epochs: int = 8, lr: float = 3e-4, batch: int = 128, device: str = "cuda", out: str = None):
    net = StsAttentionNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(data)
    rng = random.Random(0)
    stats = {"epochs": []}
    for ep in range(epochs):
        net.train()
        order = list(range(n))
        rng.shuffle(order)
        tot_v, tot_c, tot_t, tot_n = 0.0, 0.0, 0.0, 0
        for i in range(0, n, batch):
            chunk = [data[j] for j in order[i:i + batch]]
            p, c, cm, e, em, idx, tgt, ret = collate(chunk, device)
            v, cl, tl = net(p, c, cm, e, em)
            loss_v = F.mse_loss(v, ret)
            loss_c = F.cross_entropy(cl, idx)
            has_t = tgt >= 0
            loss_t = F.cross_entropy(tl[has_t], tgt[has_t]) if has_t.any() else torch.tensor(0.0, device=device)
            loss = loss_v + loss_c + 0.5 * loss_t
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            b = len(chunk)
            tot_v += float(loss_v) * b
            tot_c += float(loss_c) * b
            tot_t += float(loss_t) * b
            tot_n += b
        stat = {"epoch": ep + 1, "value_mse": tot_v / tot_n, "card_ce": tot_c / tot_n, "target_ce": tot_t / tot_n}
        stats["epochs"].append(stat)
        print(f"epoch {ep + 1}: value_mse={stat['value_mse']:.4f} card_ce={stat['card_ce']:.4f} target_ce={stat['target_ce']:.4f}", flush=True)
    if out:
        torch.save(net.state_dict(), out)
        print("saved", out)
    return net, stats


def eval_vs_heuristic(net, episodes: int = 40, seed: int = 1234, device: str = "cuda", beam: int = 24):
    """Compare attention-guided search with the pure heuristic planner on fresh fights."""
    from pcagent.games.attention_planner import plan_turn_attention

    rng = random.Random(seed)
    fights = [sts_sim.make_fight(random.Random(seed + i)) for i in range(episodes)]

    def play_out(fight, planner):
        r = random.Random(hash(str(fight.turn)) & 0xFFFF)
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
            sts_sim.end_turn(fight, r)
        return sts_sim.result(fight)

    res = {}
    for name, planner in (
        ("heuristic", lambda s: plan_turn(s, beam=beam)),
        ("attention", lambda s: plan_turn_attention(s, net, device, beam=beam)),
    ):
        wins = 0
        total = 0.0
        for f in fights:
            ff = copy.deepcopy(f)
            r = play_out(ff, planner)
            total += r
            wins += r > 0
        res[name] = {"win_rate": wins / episodes, "mean_return": total / episodes}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--beam", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "pcagent" / "games" / "attention.pt"))
    ap.add_argument("--size", type=int, default=2000, help="max records to keep")
    ap.add_argument("--player-hp", type=int, default=80)
    ap.add_argument("--enemy-scale", type=float, default=1.0)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    t0 = time.time()
    data = collect(a.episodes, a.seed, beam=a.beam, player_hp=a.player_hp, enemy_scale=a.enemy_scale)
    print(f"collected {len(data)} records in {time.time() - t0:.1f}s", flush=True)
    if len(data) > a.size:
        random.Random(0).shuffle(data)
        data = data[:a.size]
    net, stats = train(data, epochs=a.epochs, device=device, out=a.out)
    res = eval_vs_heuristic(net, episodes=30, device=device, beam=a.beam)
    print("eval:", json.dumps(res))
    Path(a.out).with_suffix(".json").write_text(json.dumps({"stats": stats, "eval": res, "records": len(data)}, indent=1))


if __name__ == "__main__":
    main()
