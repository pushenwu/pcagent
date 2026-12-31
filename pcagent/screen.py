from __future__ import annotations
import ctypes
from dataclasses import dataclass
from typing import Optional

from PIL import Image, ImageDraw

_dpi_done = False


def enable_dpi_awareness() -> None:
    global _dpi_done
    if _dpi_done:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    _dpi_done = True


@dataclass
class Rect:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


def monitors() -> list[Rect]:
    enable_dpi_awareness()
    import mss

    with mss.mss() as sct:
        return [Rect(m["left"], m["top"], m["width"], m["height"]) for m in sct.monitors[1:]]


def capture(region: Optional[Rect] = None, monitor: int = 1) -> Image.Image:
    enable_dpi_awareness()
    import mss

    with mss.mss() as sct:
        if region is not None:
            box = {"left": region.left, "top": region.top, "width": region.width, "height": region.height}
        else:
            box = sct.monitors[monitor]
        raw = sct.grab(box)
        return Image.frombytes("RGB", raw.size, raw.rgb)


def find_window(title_substr: str, exclude: tuple[str, ...] = ()) -> Optional[dict]:
    import win32gui

    hits = []

    def cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd)
        if not title or any(x.lower() in title.lower() for x in exclude):
            return
        if title_substr.lower() in title.lower():
            rect = win32gui.GetWindowRect(hwnd)
            hits.append({"hwnd": hwnd, "title": title, "rect": Rect(rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1])})

    win32gui.EnumWindows(cb, None)
    return hits[0] if hits else None


def capture_window(title_substr: str, bring_to_front: bool = False) -> tuple[Image.Image, Rect]:
    win = find_window(title_substr)
    if win is None:
        raise LookupError(f"window not found: {title_substr}")
    if bring_to_front:
        import win32gui

        win32gui.ShowWindow(win["hwnd"], 9)
        win32gui.SetForegroundWindow(win["hwnd"])
    return capture(win["rect"]), win["rect"]


def add_grid(img: Image.Image, step: int = 100) -> Image.Image:
    out = img.copy().convert("RGB")
    d = ImageDraw.Draw(out)
    w, h = out.size
    for x in range(0, w, step):
        d.line([(x, 0), (x, h)], fill=(255, 0, 0), width=1)
        d.text((x + 2, 2), str(x), fill=(255, 0, 0))
    for y in range(0, h, step):
        d.line([(0, y), (w, y)], fill=(255, 0, 0), width=1)
        d.text((2, y + 2), str(y), fill=(255, 0, 0))
    return out
