from __future__ import annotations
import ctypes
import time
from ctypes import wintypes
from .screen import enable_dpi_awareness

enable_dpi_awareness()

user32 = ctypes.windll.user32
ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008
KEYEVENTF_EXTENDEDKEY = 0x0001

VK = {
    "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "shift": 0x10, "ctrl": 0x11, "alt": 0x12,
    "esc": 0x1B, "escape": 0x1B, "space": 0x20, "pageup": 0x21, "pagedown": 0x22,
    "end": 0x23, "home": 0x24, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "insert": 0x2D, "delete": 0x2E, "win": 0x5B,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74, "f6": 0x75,
    "f7": 0x76, "f8": 0x77, "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
    "num0": 0x60, "num1": 0x61, "num2": 0x62, "num3": 0x63, "num4": 0x64,
    "num5": 0x65, "num6": 0x66, "num7": 0x67, "num8": 0x68, "num9": 0x69,
    "multiply": 0x6A, "add": 0x6B, "subtract": 0x6D, "decimal": 0x6E, "divide": 0x6F,
}
for c in "abcdefghijklmnopqrstuvwxyz0123456789":
    VK[c] = ord(c.upper())
for c in ",.;/[]\\-=~`":
    VK[c] = user32.VkKeyScanW(ord(c)) & 0xFF
VK["-"] = 0xBD
VK["="] = 0xBB
VK[","] = 0xBC
VK["."] = 0xBE
VK["/"] = 0xBF
VK[";"] = 0xBA
VK["'"] = 0xDE
VK["["] = 0xDB
VK["]"] = 0xDD
VK["\\"] = 0xDC
VK["`"] = 0xC0


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


def _send(*inputs: INPUT) -> None:
    n = len(inputs)
    arr = (INPUT * n)(*inputs)
    user32.SendInput(n, arr, ctypes.sizeof(INPUT))


def _mouse(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> INPUT:
    i = INPUT(type=0)
    i.mi = MOUSEINPUT(dx, dy, data, flags, 0, 0)
    return i


def _key(vk: int, flags: int = 0, scan: int = 0) -> INPUT:
    i = INPUT(type=1)
    i.ki = KEYBDINPUT(vk, scan, flags, 0, 0)
    return i


def screen_size() -> tuple[int, int]:
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def virtual_screen() -> tuple[int, int, int, int]:
    return (user32.GetSystemMetrics(76), user32.GetSystemMetrics(77),
            user32.GetSystemMetrics(78), user32.GetSystemMetrics(79))


def position() -> tuple[int, int]:
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def move(x: int, y: int, duration: float = 0.0) -> None:
    x, y = int(round(x)), int(round(y))
    if duration <= 0:
        user32.SetCursorPos(x, y)
        return
    sx, sy = position()
    steps = max(2, int(duration * 60))
    for i in range(1, steps + 1):
        t = i / steps
        t = t * t * (3 - 2 * t)
        user32.SetCursorPos(int(sx + (x - sx) * t), int(sy + (y - sy) * t))
        time.sleep(duration / steps)


def click(x: int | None = None, y: int | None = None, button: str = "left", clicks: int = 1, interval: float = 0.08) -> None:
    if x is not None and y is not None:
        move(x, y)
        time.sleep(0.03)
    down, up = {
        "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
        "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
    }[button]
    for i in range(clicks):
        _send(_mouse(down), _mouse(up))
        if i + 1 < clicks:
            time.sleep(interval)


def drag(x1: int, y1: int, x2: int, y2: int, duration: float = 0.25) -> None:
    move(x1, y1)
    time.sleep(0.05)
    _send(_mouse(MOUSEEVENTF_LEFTDOWN))
    time.sleep(0.04)
    steps = max(4, int(duration * 60))
    for i in range(1, steps + 1):
        t = i / steps
        user32.SetCursorPos(int(x1 + (x2 - x1) * t), int(y1 + (y2 - y1) * t))
        time.sleep(duration / steps)
    time.sleep(0.05)
    _send(_mouse(MOUSEEVENTF_LEFTUP))


def scroll(amount: int, x: int | None = None, y: int | None = None) -> None:
    if x is not None and y is not None:
        move(x, y)
        time.sleep(0.03)
    _send(_mouse(MOUSEEVENTF_WHEEL, data=int(amount * 120) & 0xFFFFFFFF))


EXTENDED_KEYS = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C, 0x6F, 0x90}


def _scan_pair(vk: int):
    scan = user32.MapVirtualKeyW(vk, 0)
    down = KEYEVENTF_SCANCODE | (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_KEYS else 0)
    up = down | KEYEVENTF_KEYUP
    return (_key(0, down, scan), _key(0, up, scan))


def key(name: str, hold: float = 0.0) -> None:
    """Scan-code key press (DirectInput friendly, like pydirectinput)."""
    vk = VK.get(name.lower())
    if vk is None:
        raise ValueError(f"unknown key: {name}")
    down, up = _scan_pair(vk)
    _send(down)
    if hold:
        time.sleep(hold)
    _send(up)


def key_hold(name: str, hold: float = 0.5) -> None:
    vk = VK.get(name.lower())
    if vk is None:
        raise ValueError(f"unknown key: {name}")
    down, up = _scan_pair(vk)
    _send(down)
    time.sleep(hold)
    _send(up)


def hotkey(*keys: str) -> None:
    vks = [VK[k.lower()] for k in keys]
    if any(v is None for v in vks):
        raise ValueError(f"unknown key in {keys}")
    downs, ups = [], []
    for vk in vks:
        d, u = _scan_pair(vk)
        downs.append(d)
        ups.append(u)
        _send(d)
        time.sleep(0.012)
    for u in reversed(ups):
        _send(u)
        time.sleep(0.012)


def focus_window(title_substr: str) -> dict | None:
    import win32con
    import win32gui
    import win32process

    win = None
    from .screen import find_window

    win = find_window(title_substr)
    if win is None:
        return None
    hwnd = win["hwnd"]
    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        fg = win32gui.GetForegroundWindow()
        if fg != hwnd:
            cur_tid = win32process.GetWindowThreadProcessId(fg)[0]
            tgt_tid = win32process.GetWindowThreadProcessId(hwnd)[0]
            user32.AttachThreadInput(cur_tid, tgt_tid, True)
            win32gui.BringWindowToTop(hwnd)
            win32gui.SetForegroundWindow(hwnd)
            user32.AttachThreadInput(cur_tid, tgt_tid, False)
        time.sleep(0.15)
    except Exception:
        pass
    return win


def client_origin(title_substr: str) -> tuple[int, int]:
    """Top-left of a window's client area in screen coordinates."""
    import win32gui
    from .screen import find_window

    win = find_window(title_substr)
    if win is None:
        raise LookupError(f"window not found: {title_substr}")
    l, t, r, b = win32gui.GetClientRect(win["hwnd"])
    ox, oy = win32gui.ClientToScreen(win["hwnd"], (0, 0))
    return ox, oy


def click_text(text: str, window: str | None = None, button: str = "left", exact: bool = False) -> bool:
    """OCR the screen (or a window), find the text and click its centre."""
    from .ocr import find_text, ocr_image
    from .screen import capture, capture_window

    if window:
        img, rect = capture_window(window)
    else:
        img, rect = capture(), None
    hits = find_text(ocr_image(img), text, exact=exact)
    if not hits:
        return False
    pick = min(hits, key=lambda it: abs(it.cx - img.width / 2))
    x, y = pick.cx, pick.cy
    if rect is not None:
        x += rect.left
        y += rect.top
    click(x, y, button=button)
    return True


def type_text(text: str, per_char_delay: float = 0.012) -> None:
    """Unicode typing via SendInput (works for Chinese in most apps)."""
    for ch in text:
        code = ord(ch)
        if ch == "\n":
            key("enter")
            continue
        for flag, c2 in ((KEYEVENTF_UNICODE, code), (KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, code)):
            _send(_key(0, flag, c2))
        time.sleep(per_char_delay)


def paste_text(text: str) -> None:
    import win32clipboard

    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardText(text, win32clipboard.CF_UNICODETEXT)
    finally:
        win32clipboard.CloseClipboard()
    time.sleep(0.05)
    hotkey("ctrl", "v")
    time.sleep(0.1)


STOP_KEY = 0x77  # F8


def stop_requested() -> bool:
    return bool(user32.GetAsyncKeyState(STOP_KEY) & 0x8000)
