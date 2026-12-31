from PIL import Image

from pcagent.agent import screen_hash
from pcagent.brain import parse_reply
from pcagent.games.slay_the_spire import summarize
from pcagent.ocr import Item, format_observation, to_lines


def test_parse_reply_plain_and_fenced():
    r = parse_reply('{"thought":"t","actions":[{"type":"click","x":1,"y":2}],"done":false}')
    assert r["actions"][0]["type"] == "click" and r["done"] is False
    r = parse_reply('```json\n{"thought":"t","actions":[],"done":true,"answer":"ok"}\n```')
    assert r["answer"] == "ok"


def test_lines_and_observation():
    items = [
        Item("Start", 0.9, 10, 10, 60, 30),
        Item("Game", 0.9, 70, 11, 120, 28),
        Item("Options", 0.9, 300, 10, 360, 30),
        Item("Quit", 0.9, 10, 200, 50, 220),
    ]
    lines = to_lines(items)
    assert len(lines) == 2 and [i.text for i in lines[0]] == ["Start", "Game", "Options"]
    obs = format_observation(items)
    assert '"Start"@(35,20)' in obs and "Options" in obs


def test_screen_hash_changes():
    a = Image.new("RGB", (200, 200), "white")
    b = Image.new("RGB", (200, 200), "black")
    assert screen_hash(a) != screen_hash(b)
    assert screen_hash(a) == screen_hash(a)


def test_sts_summarize():
    items = [Item("3/3", 0.9, 40, 900, 80, 930), Item("48/48", 0.9, 500, 100, 560, 130)]
    s = summarize(items, (1280, 1000))
    assert "3/3" in s and "48/48" in s and "我方" in s and "敌方" in s
