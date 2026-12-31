from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

from . import input as inp
from .agent import Agent, execute_action
from .config import Config
from .ocr import format_observation, ocr_image
from .screen import Rect, add_grid, capture, capture_window, find_window, monitors


def _save(img, path: str | None) -> str:
    path = path or str(Path.cwd() / "screen.png")
    img.save(path)
    return path


def cmd_shot(a):
    if a.window:
        img, rect = capture_window(a.window)
        print("window rect:", rect)
    else:
        img = capture()
    if a.grid:
        img = add_grid(img, a.grid)
    p = _save(img, a.out)
    print(f"saved {p} ({img.width}x{img.height})")


def cmd_ocr(a):
    if a.image:
        from PIL import Image

        img = Image.open(a.image)
    elif a.window:
        img, _ = capture_window(a.window)
    else:
        img = capture()
    if a.engine == "windows":
        from .ocr import ocr_windows

        items = ocr_windows(img)
    elif a.engine == "both":
        from .ocr import ocr_both

        items = ocr_both(img)
    else:
        items = ocr_image(img, scale=a.scale)
    if a.json:
        print(json.dumps([i.as_dict() for i in items], ensure_ascii=False, indent=1))
    else:
        print(format_observation(items, limit=300))


def cmd_act(a):
    if a.args[0] == "clicktext":
        text = " ".join(a.args[1:])
        ok = inp.click_text(text, window=a.window)
        print(("clicked: " if ok else "text not found: ") + text)
        return
    if a.args[0] == "focus":
        print(inp.focus_window(" ".join(a.args[1:])))
        return
    cmd = {"type": a.args[0]}
    if a.args[0] in ("click", "dblclick", "rightclick", "move"):
        cmd["x"], cmd["y"] = int(a.args[1]), int(a.args[2])
    elif a.args[0] == "drag":
        cmd.update(x1=int(a.args[1]), y1=int(a.args[2]), x2=int(a.args[3]), y2=int(a.args[4]))
    elif a.args[0] == "scroll":
        cmd["amount"] = int(a.args[1])
    elif a.args[0] == "type":
        cmd["text"] = " ".join(a.args[1:])
    elif a.args[0] == "key":
        cmd["name"] = a.args[1]
    elif a.args[0] == "hotkey":
        cmd["keys"] = a.args[1:]
    if a.window:
        ox, oy = inp.client_origin(a.window)
        for kx, ky in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
            if kx in cmd and ky in cmd:
                cmd[kx] += ox
                cmd[ky] += oy
    print(execute_action(cmd))


def cmd_plan(a):
    cfg = Config.load()
    agent = Agent(cfg, dry_run=a.dry_run, region=_parse_region(a.region))
    img, items = agent.observe()
    obs = f"screen={img.width}x{img.height}\n" + format_observation(items, limit=agent.max_ocr)
    reply = agent.brain.plan(a.task, obs, [], extra=a.extra or "", max_actions=agent.max_actions)
    print("THOUGHT:", reply.get("thought"))
    print("ACTIONS:", json.dumps(reply.get("actions"), ensure_ascii=False))
    if reply.get("answer"):
        print("ANSWER:", reply["answer"])
    if not a.dry_run:
        from .agent import execute_actions

        for l in execute_actions(reply.get("actions", [])):
            print("  ->", l)


def cmd_run(a):
    cfg = Config.load()
    agent = Agent(cfg, dry_run=a.dry_run, region=_parse_region(a.region))
    res = agent.run(a.task, max_steps=a.max_steps, extra=a.extra or "", stop_flag=inp.stop_requested)
    print("=== ANSWER ===")
    print(res.answer or "(no answer)")


def cmd_play(a):
    from .games import slay_the_spire as sts

    win = None
    for t in sts.WINDOW_TITLES:
        win = find_window(t, exclude=("Capy", "浏览器", "Edge", "Chrome"))
        if win:
            break
    if win is None:
        print("未找到《杀戮尖塔》窗口，请先启动游戏。")
        return
    print("找到窗口:", win["title"], win["rect"])
    if a.engine in ("heuristic", "attention"):
        from .games.sts_controller import StsController

        planner = None
        if a.engine == "attention":
            from .games.attention_planner import greedy_policy_plan_fn, load_model

            base = Path(__file__).parent / "games"
            ckpt = base / "attention_ppo.pt"
            if not ckpt.exists():
                ckpt = base / "attention.pt"
            if not ckpt.exists():
                print("没有注意力模型，先跑 python tools/train_ppo.py 或 tools/train_attention.py")
                return
            import torch

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            planner = greedy_policy_plan_fn(load_model(str(ckpt), device=dev), device=dev)
        inp.focus_window(win["title"])
        ctl = StsController(window=win["title"], dry_run=a.dry_run, planner=planner)
        ctl.run(max_actions=a.max_steps or 40)
        return
    cfg = Config.load()
    region = win["rect"]
    agent = Agent(cfg, dry_run=a.dry_run, region=region)
    res = agent.run(sts.task_prompt(a.mission), max_steps=a.max_steps, extra=sts.GUIDE,
                    stop_flag=inp.stop_requested, summarize=sts.summarize)
    print("=== ANSWER ===")
    print(res.answer or "(no answer)")


def cmd_auto(a):
    from .games.sts_autoplay import AutoPlayer

    win = None
    for t in ("Slay the Spire", "杀戮尖塔"):
        win = find_window(t, exclude=("Capy", "浏览器", "Edge", "Chrome"))
        if win:
            break
    if win is None:
        print("未找到《杀戮尖塔》窗口，请先启动游戏。")
        return
    inp.focus_window(win["title"])
    ap = AutoPlayer(window=win["title"], dry_run=a.dry_run)
    print("autoplay:", ap.run(max_steps=a.max_steps))


def print_windows():
    import win32gui

    def cb(hwnd, acc):
        if win32gui.IsWindowVisible(hwnd):
            t = win32gui.GetWindowText(hwnd)
            if t:
                acc.append((t, win32gui.GetWindowRect(hwnd)))

    acc = []
    win32gui.EnumWindows(cb, acc)
    for t, r in acc:
        print(f"{t}  {r}")


def _parse_region(s: str | None) -> Rect | None:
    if not s:
        return None
    x, y, w, h = [int(v) for v in s.split(",")]
    return Rect(x, y, w, h)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    p = argparse.ArgumentParser(prog="pcagent", description="读屏 + 推理 + 操作电脑的本地工具")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("shot", help="截图")
    s.add_argument("--out")
    s.add_argument("--grid", type=int, nargs="?", const=100)
    s.add_argument("--window")
    s.set_defaults(fn=cmd_shot)

    s = sub.add_parser("ocr", help="OCR 当前屏幕")
    s.add_argument("--image")
    s.add_argument("--window")
    s.add_argument("--engine", choices=["rapidocr", "windows", "both"], default="rapidocr")
    s.add_argument("--scale", type=float, default=1.0, help="放大倍数（小字号时可试 1.5）")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_ocr)

    s = sub.add_parser("act", help="直接执行一个动作: click X Y | type ... | key enter | scroll -3 | drag x1 y1 x2 y2 | hotkey ctrl s | clicktext 文字 | focus 窗口名")
    s.add_argument("args", nargs="+")
    s.add_argument("--window", help="按窗口客户端坐标解释这个动作")
    s.set_defaults(fn=cmd_act)

    s = sub.add_parser("plan", help="观察一次并让模型给动作（不循环）")
    s.add_argument("task")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--extra")
    s.add_argument("--region")
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("run", help="循环: 观察→推理→执行")
    s.add_argument("task")
    s.add_argument("--max-steps", type=int)
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--extra")
    s.add_argument("--region")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("play", help="玩《杀戮尖塔》")
    s.add_argument("--engine", choices=["heuristic", "attention", "llm"], default="heuristic",
                   help="heuristic: 本地读状态+搜索出牌；attention: 注意力价值网络引导的全局搜索；llm: 让大模型看图决策")
    s.add_argument("--mission", default="打赢当前这场战斗并继续推进")
    s.add_argument("--max-steps", type=int)
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_play)

    s = sub.add_parser("auto", help="自动玩：战斗用搜索出牌，地图/奖励/休息/事件自动处理，直到通关或失败")
    s.add_argument("--max-steps", type=int, default=3000)
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_auto)

    s = sub.add_parser("machines", help="列出显示器")
    s.set_defaults(fn=lambda a: print(monitors()))

    s = sub.add_parser("windows", help="列出当前可见窗口")
    s.set_defaults(fn=lambda a: print_windows())

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
