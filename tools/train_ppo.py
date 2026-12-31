"""PPO self-play training of the attention policy/value network on the STS simulator."""
from __future__ import annotations
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pcagent.games import sts_sim
from pcagent.games.attention_net import StsAttentionNet
from pcagent.games.sts_rl import act, evaluate_actions, hand_len

GAMMA = 1.0
LAM = 0.95


def rollout(net, rng: random.Random, episodes: int, device: str, max_turns: int = 30):
    buf = []
    returns = []
    for _ in range(episodes):
        f = sts_sim.make_fight(rng)
        steps = []
        while not sts_sim.done(f) and f.turn < max_turns:
            st = f.state
            a, tgt, logp, val, _ = act(net, st, device, deterministic=False)
            steps.append((copy.deepcopy(st), a, tgt, logp, val))
            if a == hand_len(st):  # END TURN
                sts_sim.end_turn(f, rng)
            else:
                sts_sim.play(f, a, tgt if tgt >= 0 else -1)
        ret = sts_sim.result(f)
        returns.append(ret)
        n = len(steps)
        adv = [0.0] * n
        gae = 0.0
        for i in reversed(range(n)):
            next_v = steps[i + 1][4] if i + 1 < n else 0.0
            terminal = (i == n - 1)
            reward = ret if terminal else 0.0
            delta = reward + GAMMA * next_v * (0.0 if terminal else 1.0) - steps[i][4]
            gae = delta + GAMMA * LAM * (0.0 if terminal else 1.0) * gae
            adv[i] = gae
        vals = torch.tensor([s[4] for s in steps])
        advs = torch.tensor(adv)
        tgts = (advs + vals).tolist()
        for i, (st, a, tgt, logp, val) in enumerate(steps):
            buf.append({"state": st, "action": a, "target": tgt, "logp": logp, "adv": adv[i], "ret": tgts[i]})
    return buf, returns


def ppo_update(net, opt, buf, device: str, ppo_epochs: int = 4, minibatch: int = 128,
               clip: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.01):
    n = len(buf)
    if n == 0:
        return {}
    states = [b["state"] for b in buf]
    actions = [b["action"] for b in buf]
    targets = [b["target"] for b in buf]
    old_logp = torch.tensor([b["logp"] for b in buf], device=device, dtype=torch.float32)
    adv = torch.tensor([b["adv"] for b in buf], device=device, dtype=torch.float32)
    ret = torch.tensor([b["ret"] for b in buf], device=device, dtype=torch.float32)
    if adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    vf_mask = [True] * n
    idx = list(range(n))
    stats = {"policy": 0.0, "value": 0.0, "entropy": 0.0, "n": 0}
    for _ in range(ppo_epochs):
        random.shuffle(idx)
        for s in range(0, n, minibatch):
            mb = idx[s:s + minibatch]
            lp_new, ent, v_pred = evaluate_actions(
                net, [states[i] for i in mb], [actions[i] for i in mb], [targets[i] for i in mb], vf_mask, device)
            ratio = torch.exp(lp_new - old_logp[mb])
            a = adv[mb]
            pg1 = ratio * a
            pg2 = torch.clamp(ratio, 1 - clip, 1 + clip) * a
            policy_loss = -torch.min(pg1, pg2).mean()
            value_loss = nn.functional.mse_loss(v_pred, ret[mb])
            entropy = ent.mean()
            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            stats["policy"] += float(policy_loss) * len(mb)
            stats["value"] += float(value_loss) * len(mb)
            stats["entropy"] += float(entropy) * len(mb)
            stats["n"] += len(mb)
    for k in ("policy", "value", "entropy"):
        stats[k] /= max(1, stats["n"])
    return stats


def greedy_eval(net, episodes: int, seed: int, device: str):
    rng = random.Random(seed)
    wins, tot = 0, 0.0
    for _ in range(episodes):
        f = sts_sim.make_fight(rng)
        while not sts_sim.done(f) and f.turn < 30:
            st = f.state
            a, tgt, _, _, _ = act(net, st, device, deterministic=True)
            if a == hand_len(st):
                sts_sim.end_turn(f, rng)
            else:
                sts_sim.play(f, a, tgt if tgt >= 0 else -1)
        r = sts_sim.result(f)
        tot += r
        wins += r > 0
    return {"win_rate": wins / episodes, "mean_return": tot / episodes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=160)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default=str(ROOT / "pcagent" / "games" / "attention_ppo.pt"))
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--init", default="")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = random.Random(a.seed)
    net = StsAttentionNet().to(device)
    if a.init and Path(a.init).exists():
        net.load_state_dict(torch.load(a.init, map_location=device), strict=False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    best = -1e9
    history = []
    t0 = time.time()
    for it in range(1, a.iterations + 1):
        net.eval()
        buf, rets = rollout(net, rng, a.episodes, device)
        net.train()
        stats = ppo_update(net, opt, buf, device)
        mean_ret = sum(rets) / len(rets)
        history.append({"it": it, "mean_return": mean_ret, "win_rate": sum(r > 0 for r in rets) / len(rets), **stats})
        if it % 10 == 0 or it == a.iterations:
            ev = greedy_eval(net, 40, 4242, device)
            print(f"it {it}: train_ret={mean_ret:.3f} win={sum(r > 0 for r in rets) / len(rets):.2f} "
                  f"| greedy win={ev['win_rate']:.2f} ret={ev['mean_return']:.3f} "
                  f"| v_loss={stats['value']:.3f} ent={stats['entropy']:.2f} ({time.time() - t0:.0f}s)", flush=True)
            if ev["mean_return"] > best:
                best = ev["mean_return"]
                torch.save(net.state_dict(), a.out)
        else:
            print(f"it {it}: train_ret={mean_ret:.3f} v_loss={stats['value']:.3f} ent={stats['entropy']:.2f}", flush=True)
    print("saved", a.out, "best", best)
    Path(a.out).with_suffix(".json").write_text(json.dumps(history, indent=0))


if __name__ == "__main__":
    main()
