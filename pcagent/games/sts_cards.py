from __future__ import annotations
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from .sts_model import Card

_PATH = Path(__file__).parent / "cards.json"
_DB: dict[str, Card] | None = None


def load() -> dict[str, Card]:
    global _DB
    if _DB is None:
        raw = json.loads(_PATH.read_text(encoding="utf-8"))
        _DB = {}
        for name, d in raw.items():
            _DB[name] = Card(
                name=name, cost=int(d.get("cost", 0)), type=d.get("type", "skill"),
                damage=int(d.get("damage", 0)), hits=int(d.get("hits", 1)),
                block=int(d.get("block", 0)), vuln=int(d.get("vuln", 0)),
                weak=int(d.get("weak", 0)), strength=int(d.get("strength", 0)),
                draw=int(d.get("draw", 0)), energy_gain=int(d.get("energy_gain", 0)),
                aoe=bool(d.get("aoe", False)), x_cost=int(d.get("cost", 0)) < 0,
                exhaust=bool(d.get("exhaust", False)),
                needs_target=(int(d.get("damage", 0)) > 0 or int(d.get("vuln", 0)) > 0 or int(d.get("weak", 0)) > 0) and not bool(d.get("aoe", False)),
            )
    return _DB


ZH_ALIASES = {
    "打击": "Strike", "防御": "Defend", "重击": "Bash", "痛击": "Bash", "愤怒": "Anger", "碰撞": "Body Slam",
    "冲突": "Clash", "顺劈斩": "Cleave", "晾衣绳": "Clothesline", "屈伸": "Flex", "头槌": "Headbutt",
    "重刃": "Heavy Blade", "铁斩波": "Iron Wave", "完美打击": "Perfected Strike", "剑柄打击": "Pommel Strike",
    "耸肩无视": "Shrug It Off", "剑刃回旋镖": "Sword Boomerang", "雷霆一击": "Thunderclap",
    "坚韧不拔": "True Grit", "双重打击": "Twin Strike", "战吼": "Warcry", "狂野打击": "Wild Strike",
    "战斗恍惚": "Battle Trance", "血债血偿": "Blood for Blood", "放血": "Bloodletting",
    "燃烧契约": "Burning Pact", "大屠杀": "Carnage", "自燃": "Combust", "黑暗之拥": "Dark Embrace",
    "缴械": "Disarm", "飞踢": "Dropkick", "双持": "Dual Wield", "巩固": "Entrench", "进化": "Evolve",
    "无惧疼痛": "Feel No Pain", "喷火": "Fire Breathing", "火焰屏障": "Flame Barrier",
    "幽灵铠甲": "Ghostly Armor", "地狱之刃": "Infernal Blade", "燃烧": "Inflame", "威吓": "Intimidate",
    "金属化": "Metallicize", "硬撑": "Power Through", "连击": "Pummel", "怒气": "Rage", "暴走": "Rampage",
    "鲁莽冲锋": "Reckless Charge", "撕裂": "Rupture", "灼热攻击": "Searing Blow",
    "重整精神": "Second Wind", "见红": "Seeing Red", "哨兵": "Sentinel", "断魂": "Sever Soul",
    "震荡波": "Shockwave", "发现弱点": "Spot Weakness", "上勾拳": "Uppercut", "旋风斩": "Whirlwind",
    "壁垒": "Barricade", "狂暴": "Berserk", "重锤": "Bludgeon", "残暴": "Brutality", "腐化": "Corruption",
    "恶魔形态": "Demon Form", "二连击": "Double Tap", "发掘": "Exhume", "进食": "Feed",
    "恶魔之火": "Fiend Fire", "献祭": "Immolate", "岿然不动": "Impervious", "主宰": "Juggernaut",
    "突破极限": "Limit Break", "祭献": "Offering", "收割": "Reaper",
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def lookup(name: str, threshold: float = 0.72) -> Card | None:
    """Fuzzy match an OCR'd card name (English or Chinese) to the card database."""
    db = load()
    if name in db:
        return db[name].copy()
    zh = ZH_ALIASES.get(name.strip())
    if zh and zh in db:
        return db[zh].copy()
    n = _norm(name)
    if not n:
        return None
    best, bs = None, 0.0
    for k in db:
        s = SequenceMatcher(None, n, _norm(k)).ratio()
        if s > bs:
            best, bs = k, s
    if best is not None and bs >= threshold:
        return db[best].copy()
    return None
