from __future__ import annotations
import time

from .. import input as inp
from ..ocr import find_text, ocr_image
from ..screen import capture_window
from .sts_ocr import detect_intents, parse_state
from .sts_planner import describe_plan, plan_turn


class StsController:
    """Heuristic-loop player: observe window -> parse OCR -> beam-search play -> click."""

    def __init__(self, window: str = "Slay the Spire", dry_run: bool = False, verbose: bool = True, planner=None):
        self.window = window
        self.dry_run = dry_run
        self.verbose = verbose
        self.planner = planner or plan_turn

    def observe(self):
        img, rect = capture_window(self.window, bring_to_front=False)
        items = ocr_image(img)
        return img, rect, items

    def _click(self, rect, point, label=""):
        x, y = point[0] + rect.left, point[1] + rect.top
        if self.verbose:
            print(f"   click {label} at screen ({x},{y})")
        if not self.dry_run:
            inp.click(x, y)
            time.sleep(0.3)

    def play_turn(self) -> str:
        """Do one action (a card or end turn). Returns 'play' | 'end' | 'stuck'."""
        for _ in range(6):
            img, rect, items = self.observe()
            parsed = parse_state(items, img.size)
            if parsed.state.hand and parsed.anchors.end_turn is not None:
                break
            time.sleep(0.8)  # enemy turn animation / reward screen
        st, anc = parsed.state, parsed.anchors
        if st.enemies and anc.enemy_hp and not any(e.intent for e in st.enemies):
            detect_intents(img, anc, st)
        if self.verbose:
            print(f"hp={st.player_hp} energy={st.energy} hand={[c.name for c in st.hand]} "
                  f"enemies={[e.hp for e in st.enemies]} intents={[e.intent for e in st.enemies]} end_turn={anc.end_turn}")
            for wmsg in parsed.warnings:
                print("   !", wmsg)
        plan = self.planner(st)
        if not plan:
            if anc.end_turn is None:
                return "stuck"
            self._click(rect, anc.end_turn, "end turn")
            return "end"
        if self.verbose:
            print("   plan:", describe_plan(st, plan))
        idx, target = plan[0]
        if idx >= len(anc.hand):
            return "stuck"
        self._click(rect, anc.hand[idx], st.hand[idx].name)
        if target >= 0 and target < len(anc.enemies):
            self._click(rect, anc.enemies[target], f"enemy {target + 1}")
        return "play"

    def run(self, max_actions: int = 60):
        for i in range(max_actions):
            if inp.stop_requested():
                print("stopped by F8")
                break
            r = self.play_turn()
            if r == "stuck":
                print("stuck: could not read the screen state; stopping")
                break
            time.sleep(0.4)
        else:
            print("max actions reached")
