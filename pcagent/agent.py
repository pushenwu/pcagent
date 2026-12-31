from __future__ import annotations
import hashlib
import time
from dataclasses import dataclass, field

from PIL import Image

from . import input as inp
from .brain import Brain
from .config import Config
from .ocr import Item, format_observation, ocr_image
from .screen import Rect, capture

WAIT_AFTER_ACTION = 0.55


def screen_hash(img: Image.Image, box: int = 32) -> str:
    small = img.resize((box, box)).convert("L")
    return hashlib.md5(small.tobytes()).hexdigest()[:10]


def execute_action(a: dict, dry_run: bool = False) -> str:
    t = a.get("type")
    desc = f"{t} {a}"
    if dry_run:
        return "DRY " + desc
    if t == "click":
        inp.click(int(a["x"]), int(a["y"]))
    elif t == "dblclick":
        inp.click(int(a["x"]), int(a["y"]), clicks=2)
    elif t == "rightclick":
        inp.click(int(a["x"]), int(a["y"]), button="right")
    elif t == "move":
        inp.move(int(a["x"]), int(a["y"]))
    elif t == "drag":
        inp.drag(int(a["x1"]), int(a["y1"]), int(a["x2"]), int(a["y2"]))
    elif t == "scroll":
        inp.scroll(int(a.get("amount", -3)))
    elif t == "type":
        inp.type_text(str(a.get("text", "")))
    elif t == "key":
        inp.key(str(a.get("name", "enter")))
    elif t == "hotkey":
        inp.hotkey(*[str(k) for k in a.get("keys", [])])
    elif t == "wait":
        time.sleep(int(a.get("ms", 500)) / 1000)
    elif t == "open":
        inp.key("win")
        time.sleep(0.4)
        inp.type_text(str(a.get("name", "")))
        time.sleep(0.6)
        inp.key("enter")
        time.sleep(1.0)
    else:
        return f"UNKNOWN action: {t}"
    time.sleep(WAIT_AFTER_ACTION)
    return desc


def execute_actions(actions: list[dict], dry_run: bool = False, stop_flag=None) -> list[str]:
    logs = []
    for a in actions:
        if stop_flag is not None and stop_flag():
            logs.append("STOPPED by user (F8)")
            break
        try:
            logs.append(execute_action(a, dry_run=dry_run))
        except Exception as e:  # noqa: BLE001
            logs.append(f"ERROR {a}: {e}")
    return logs


@dataclass
class Step:
    index: int
    thought: str
    actions: list
    done: bool
    answer: str
    changed: bool
    n_ocr: int
    raw_reply: str = ""


@dataclass
class RunResult:
    steps: list[Step] = field(default_factory=list)
    answer: str = ""
    stopped: bool = False


class Agent:
    def __init__(self, cfg: Config | None = None, dry_run: bool = False, region: Rect | None = None, verbose: bool = True):
        self.cfg = cfg or Config.load()
        self.brain = Brain(self.cfg)
        self.dry_run = dry_run
        self.region = region
        self.verbose = verbose
        self.history: list[str] = []
        self.max_actions = int(self.cfg.get("max_actions_per_step", 6))
        self.max_ocr = int(self.cfg.get("max_ocr_items", 120))

    def observe(self) -> tuple[Image.Image, list[Item]]:
        img = capture(self.region)
        return img, ocr_image(img)

    def run(self, task: str, max_steps: int | None = None, extra: str = "", stop_flag=None, summarize=None) -> RunResult:
        max_steps = max_steps or int(self.cfg.get("max_steps", 12))
        res = RunResult()
        prev_hash = None
        for i in range(1, max_steps + 1):
            if stop_flag is not None and stop_flag():
                res.stopped = True
                break
            img, items = self.observe()
            h = screen_hash(img)
            changed = prev_hash is not None and h != prev_hash
            obs = format_observation(items, limit=self.max_ocr)
            obs = f"screen={img.width}x{img.height}\n" + obs
            if summarize is not None:
                try:
                    obs += "\n\nSTATE SUMMARY:\n" + summarize(items, img.size)
                except Exception:
                    pass
            try:
                reply = self.brain.plan(task, obs, self.history[-12:], extra=extra, max_actions=self.max_actions)
            except Exception as e:  # noqa: BLE001
                self.history.append(f"step {i}: brain error: {e}")
                res.answer = f"brain error: {e}"
                break
            actions = reply.get("actions", []) or []
            logs = execute_actions(actions, dry_run=self.dry_run, stop_flag=stop_flag)
            step = Step(i, reply.get("thought", ""), actions, bool(reply.get("done")), reply.get("answer", ""), changed, len(items))
            res.steps.append(step)
            if self.verbose:
                print(f"[step {i}] thought: {step.thought}")
                for l in logs:
                    print("   ->", l)
                print(f"   ocr_items={len(items)} screen_changed={changed}")
            self.history.append(f"step {i}: thought={step.thought} | actions={actions} | outcome={logs} | changed={changed}")
            prev_hash = h
            if self.dry_run:
                time.sleep(0.2)
            if reply.get("done"):
                res.answer = reply.get("answer", "")
                break
            if actions and not any(a.get("type") == "wait" for a in actions):
                # let UI settle, then grab hash for change detection
                time.sleep(0.15)
        return res
