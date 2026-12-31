"""Build pcagent/games/cards.json from the scraped card dataset (latioswang/sts)."""
from __future__ import annotations
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = Path.home() / ".capy" / "work" / "cards_raw.json"
OUT = ROOT / "pcagent" / "games" / "cards.json"

DMG = re.compile(r"Deal (\d+) damage")
DMG_TIMES = re.compile(r"Deal (\d+) damage (\d+) times")
BLOCK = re.compile(r"Gain (\d+) Block")
VULN = re.compile(r"Apply (\d+) Vulnerable")
WEAK = re.compile(r"Apply (\d+) Weak")
STR = re.compile(r"Gain (\d+) Strength")
DRAW = re.compile(r"Draw (\d+) cards?")
ENERGY = re.compile(r"Gain (\d+) \[E\]|Gain (\d+) energy|Gain (\d+) \[energy\]")


def parse(card: dict) -> dict:
    desc = card.get("description", "") or ""
    up = card.get("description_upgraded", "") or ""
    e = {"damage": 0, "hits": 1, "block": 0, "vuln": 0, "weak": 0, "strength": 0,
         "draw": 0, "energy_gain": 0, "aoe": False, "exhaust": "Exhaust" in up or "Exhaust" in desc}
    t = DMG_TIMES.search(desc)
    if t:
        e["damage"], e["hits"] = int(t.group(1)), int(t.group(2))
    else:
        m = DMG.search(desc)
        if m:
            e["damage"] = int(m.group(1))
    m = BLOCK.search(desc)
    if m:
        e["block"] = int(m.group(1))
    for key, rx in (("vuln", VULN), ("weak", WEAK), ("strength", STR), ("draw", DRAW)):
        m = rx.search(desc)
        if m:
            e[key] = int(m.group(1))
    m = ENERGY.search(desc)
    if m:
        e["energy_gain"] = int(next(g for g in m.groups() if g))
    if "ALL enemies" in desc or "ALL enemies" in up or "all enemies" in desc.lower():
        e["aoe"] = True
    return e


def main():
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    out = {}
    for group, cards in raw.items():
        for c in cards:
            name = c.get("name")
            if not name:
                continue
            cost = c.get("cost", 0)
            eff = parse(c)
            card = {"name": name, "type": c.get("type", "skill"), "cost": cost, **eff}
            if name in out and out[name]["cost"] != cost:
                name = f"{name} ({group})"
            out[name] = card
    # dedupe identical entries
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    print("cards:", len(out))
    for k in ["Strike", "Defend", "Bash", "Anger", "Cleave", "Shrug It Off", "Pommel Strike"]:
        print(k, out.get(k))


if __name__ == "__main__":
    main()
