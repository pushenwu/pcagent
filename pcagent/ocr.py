from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image

_engine = None


def engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
    return _engine


@dataclass
class Item:
    text: str
    score: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def cx(self) -> int:
        return (self.x1 + self.x2) // 2

    @property
    def cy(self) -> int:
        return (self.y1 + self.y2) // 2

    def as_dict(self) -> dict:
        return {"text": self.text, "score": round(self.score, 2), "cx": self.cx, "cy": self.cy,
                "x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}


_CJK_GAP = re.compile(r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])\s+(?=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])")


def ocr_windows(img: Image.Image, lang: str = "zh-Hans") -> list[Item]:
    """Windows.Media.Ocr through the winocr package (fast, CJK aware)."""
    try:
        import winocr
    except ImportError:
        return []
    try:
        import asyncio

        loop = asyncio.new_event_loop()
        try:
            res = loop.run_until_complete(winocr.recognize_pil(img, lang))
        finally:
            loop.close()
    except Exception:
        return []
    items: list[Item] = []
    for line in res.lines:
        words = line.words
        if not words:
            continue
        x1 = min(w.bounding_rect.x for w in words)
        y1 = min(w.bounding_rect.y for w in words)
        x2 = max(w.bounding_rect.x + w.bounding_rect.width for w in words)
        y2 = max(w.bounding_rect.y + w.bounding_rect.height for w in words)
        text = _CJK_GAP.sub("", line.text.strip())
        if text:
            items.append(Item(text=text, score=0.9, x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2)))
    return items


def ocr_image(img: Image.Image, min_score: float = 0.4, scale: float = 1.0, engine_name: str = "rapidocr") -> list[Item]:
    """Recognise text. scale>1 upscales first, which helps small game fonts."""
    if engine_name == "windows":
        return ocr_windows(img)
    arr = np.array(img.convert("RGB"))[:, :, ::-1]
    if scale != 1.0:
        import cv2

        arr = cv2.resize(arr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    result, _ = engine()(arr)
    items: list[Item] = []
    if not result:
        return items
    for box, text, score in result:
        if float(score) < min_score or not text.strip():
            continue
        xs = [int(p[0] / scale) for p in box]
        ys = [int(p[1] / scale) for p in box]
        items.append(Item(text=text.strip(), score=float(score), x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)))
    return items


def ocr_fast(img: Image.Image, min_items: int = 8) -> list[Item]:
    """Windows OCR first (about 10x faster than RapidOCR), fall back if it read too little."""
    items = ocr_windows(img)
    if len(items) >= min_items:
        return items
    return ocr_image(img)


def ocr_both(img: Image.Image) -> list[Item]:
    """Merge Windows OCR and RapidOCR results (dedupe overlapping boxes)."""
    a = ocr_windows(img)
    b = ocr_image(img)
    out = list(a)
    for it in b:
        dup = any(abs(it.cx - o.cx) < 12 and abs(it.cy - o.cy) < 12 for o in a)
        if not dup:
            out.append(it)
    return out


def to_lines(items: Iterable[Item], tolerance: int = 14) -> list[list[Item]]:
    """Group OCR boxes into visual rows (top-to-bottom, left-to-right)."""
    rows: list[list[Item]] = []
    for it in sorted(items, key=lambda i: (i.cy, i.x1)):
        if rows and abs(it.cy - rows[-1][0].cy) <= tolerance:
            rows[-1].append(it)
        else:
            rows.append([it])
    return [sorted(r, key=lambda i: i.x1) for r in rows]


def format_observation(items: Iterable[Item], limit: int = 120, width: int = 0) -> str:
    lines = to_lines(items)
    out: list[str] = []
    count = 0
    for row in lines:
        if count >= limit:
            break
        parts = [f'"{it.text}"@({it.cx},{it.cy})' for it in row]
        out.append(" | ".join(parts))
        count += len(row)
    header = f"screen={width}x{0}" if width else ""
    return (header + "\n" if header else "") + "\n".join(out)


def find_text(items: Iterable[Item], text: str, exact: bool = False) -> list[Item]:
    t = text.strip().lower()
    out = []
    for it in items:
        s = it.text.strip().lower()
        if (s == t) if exact else (t in s):
            out.append(it)
    return out
