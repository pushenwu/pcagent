from __future__ import annotations
import re
from typing import Iterable

from ..ocr import Item

WINDOW_TITLES = ["Slay the Spire", "杀戮尖塔"]

GUIDE = """
你正在替玩家玩《杀戮尖塔》(Slay the Spire)。按回合读屏并行动：

战斗画面要抓到的信息：
- 能量：左下角能量球上的 "3/3" 之类数字。
- 手牌：屏幕底部一排卡牌名，每张卡左上角的数字是费用。点击卡牌名中心选中，再点击敌人（或屏幕中部）打出；不需要目标的卡点击即生效。
- 敌人：屏幕中上方的名字、"48/48" 之类血量、头顶意图数字（攻击力 / 防御 / 增益）。
- 结束回合：右下角按钮（中文界面是"结束回合" / 英文 "End Turn"）。

决策原则：
1. 先看敌人意图的总伤害，能用防御牌挡住就挡；算出能斩杀某个敌人时优先斩杀。
2. 能打完的牌尽量打，但不要浪费能量在打不出的牌上；能量用完或没有可打的牌时点"结束回合"。
3. 战斗结束后的奖励界面：优先拿能配合当前牌组的卡，也可以跳过去；Boss 遗物按收益选。
4. 地图选路线时优先走精英/问号/商店之间的平衡路线；血量低时避开精英。
5. 每次只描述并执行一步（出牌 / 结束回合 / 选奖励），等画面变化后再继续。
6. 如果屏幕看不清或没有变化，先 wait 800ms 再观察。
"""

_FRACTION = re.compile(r"^\d{1,3}\s*/\s*\d{1,3}$")


def summarize(items: Iterable[Item], size: tuple[int, int]) -> str:
    """把 OCR 结果按位置粗分为 我方底部 与 敌人区域，供模型快速读状态。"""
    w, h = size
    mine, theirs, others = [], [], []
    for it in items:
        t = it.text.strip()
        if _FRACTION.match(t):
            (mine if it.cy > h * 0.72 else theirs).append(t)
        elif it.cy > h * 0.72:
            mine.append(t)
        elif it.cy < h * 0.45:
            theirs.append(t)
    parts = []
    if mine:
        parts.append("我方/底部: " + " ".join(mine[:24]))
    if theirs:
        parts.append("敌方/上方: " + " ".join(theirs[:16]))
    return "\n".join(parts)


def task_prompt(mission: str = "打赢当前这场战斗并继续推进") -> str:
    return (
        "在《杀戮尖塔》窗口中操作。" + mission +
        " 每一步：先读屏（能量、手牌、敌人意图、血量），再给出不超过 6 个动作（点击手牌、点击目标、点击结束回合等）。"
    )
