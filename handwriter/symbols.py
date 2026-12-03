"""Символы, которых нет в шаблоне почерка, но без них не обойтись в физике:
греческие буквы, степени и индексы, корень, «≈», градус…

Сначала берутся похожие буквы вашего же почерка (ρ — это рукописная p, π — п, ² — уменьшенная
и поднятая 2). Чего нельзя получить из почерка, рисуется линиями той же толщины, что у ручки.
Если вписать такой символ в шаблон (вкладка 1, «Свои доп. символы» → «Дописать»), программа
сама возьмёт ваш настоящий вариант вместо замены.
"""
import math
import random
import zlib

import cv2
import numpy as np

from .extract import trim

SUP_CHARS, SUP_BASE = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+"
SUB_CHARS, SUB_BASE = "₀₁₂₃₄₅₆₇₈₉", "0123456789"

# Похожая буква из почерка (рукописные ρ и p, ν и v, π и п пишутся почти одинаково).
FALLBACK_EXTRA = {
    "ρ": "p", "ν": "v", "π": "п", "α": "a", "ω": "w", "γ": "у", "κ": "к", "χ": "x", "ο": "o",
    "ι": "i", "υ": "u", "ϑ": "θ", "∆": "Δ", "ϕ": "φ", "∙": "·", "⋅": "·", "≅": "≈", "Ρ": "P",
}

# Получаются из буквы почерка преобразованием: (исходная буква, как)
DERIVED_EXTRA = {
    "ε": ("з", "mirror"),
    "·": (".", "mid"),
    "η": ("n", "tail_right"),
    "μ": ("u", "tail_left"),
    "φ": ("о", "phi"),
    "θ": ("о", "theta"),
}
for _s, _b in zip(SUP_CHARS, SUP_BASE):
    DERIVED_EXTRA[_s] = (_b, "sup")
for _s, _b in zip(SUB_CHARS, SUB_BASE):
    DERIVED_EXTRA[_s] = (_b, "sub")


def _wave(y0, amp=0.1, x0=0.05, x1=0.95, n=14):
    return [(x0 + (x1 - x0) * t / (n - 1), y0 - amp * math.sin(2 * math.pi * t / (n - 1))) for t in range(n)]


def _circle(cx, cy, r, n=18):
    return [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n + 1)]


# Рисуются линиями: координаты в высотах строчных букв, y = 0 — строка, вверх — минус.
SYNTH = {
    # дефис, минус и тире — просто черта ручкой на середине строчных: «p – ?», «a − b»
    "‐": [[(0.04, -0.44), (0.5, -0.47)]],
    "−": [[(0.06, -0.5), (0.74, -0.52)]],
    "–": [[(0.02, -0.46), (1.0, -0.49)]],
    "—": [[(0.02, -0.46), (1.45, -0.5)]],
    "Δ": [[(0.05, 0.0), (0.58, -1.5), (1.1, 0.02), (0.0, 0.0)]],
    "λ": [[(0.1, -1.6), (0.28, -1.5), (0.98, 0.02)], [(0.58, -0.8), (0.05, 0.04)]],
    "τ": [[(0.0, -0.88), (0.18, -1.0), (0.98, -1.0)], [(0.52, -1.0), (0.46, -0.15), (0.6, 0.0), (0.78, -0.06)]],
    "ζ": [[(0.18, -1.6), (0.82, -1.62), (0.2, -0.38), (0.16, -0.1), (0.36, 0.0), (0.7, 0.05), (0.74, 0.3),
           (0.56, 0.58)]],
    "ξ": [[(0.25, -1.62), (0.8, -1.62)], [(0.75, -1.6), (0.3, -1.4), (0.35, -0.95), (0.65, -0.85), (0.25, -0.75),
                                          (0.18, -0.2), (0.4, 0.0), (0.72, 0.08), (0.7, 0.32), (0.55, 0.55)]],
    "√": [[(0.0, -0.55), (0.16, -0.66), (0.42, 0.04), (0.82, -1.52), (1.55, -1.52)]],
    "≈": [_wave(-0.72), _wave(-0.3)],
    "°": [_circle(0.22, -1.38, 0.2)],
    "±": [[(0.1, -0.75), (0.95, -0.75)], [(0.52, -1.18), (0.52, -0.32)], [(0.1, -0.02), (0.95, -0.02)]],
    "≤": [[(0.92, -1.15), (0.1, -0.72), (0.92, -0.32)], [(0.1, -0.05), (0.92, -0.05)]],
    "≥": [[(0.1, -1.15), (0.92, -0.72), (0.1, -0.32)], [(0.1, -0.05), (0.92, -0.05)]],
    "≠": [[(0.1, -0.7), (0.95, -0.7)], [(0.1, -0.3), (0.95, -0.3)], [(0.72, -1.05), (0.32, 0.05)]],
    "→": [[(0.0, -0.5), (1.15, -0.5)], [(0.88, -0.72), (1.15, -0.5), (0.88, -0.28)]],
    "∞": [[(0.6, -0.5), (0.4, -0.78), (0.15, -0.75), (0.05, -0.5), (0.15, -0.25), (0.4, -0.22), (0.6, -0.5),
           (0.8, -0.78), (1.05, -0.75), (1.15, -0.5), (1.05, -0.25), (0.8, -0.22), (0.6, -0.5)]],
    "β": [[(0.12, 0.6), (0.15, -1.3), (0.35, -1.6), (0.65, -1.55), (0.7, -1.15), (0.4, -0.9), (0.8, -0.65),
           (0.82, -0.2), (0.5, 0.02), (0.15, -0.1)]],
    "σ": [[(1.05, -0.95), (0.45, -0.95), (0.12, -0.7), (0.1, -0.25), (0.35, 0.02), (0.7, -0.15), (0.78, -0.6),
           (0.55, -0.95)]],
    "Σ": [[(0.95, -1.5), (0.08, -1.5), (0.6, -0.75), (0.08, 0.0), (0.98, 0.0)]],
    "Ω": [[(0.05, 0.0), (0.38, 0.0), (0.12, -0.45), (0.15, -1.15), (0.55, -1.5), (0.95, -1.15), (0.98, -0.45),
           (0.72, 0.0), (1.05, 0.0)]],
}


def _seed(*parts):
    return zlib.crc32(repr(parts).encode("utf-8"))


def _stroke_img(paths, xh, sw, alpha, rng, jitter=0.035):
    """Рисует ломаные (в единицах xh) толщиной ручки.
    Возвращает (картинка 0…1, top, left): где верх и левый край картинки, px от начала координат."""
    pts = [[(x + rng.uniform(-1, 1) * jitter, y + rng.uniform(-1, 1) * jitter) for x, y in p] for p in paths]
    slant = rng.uniform(-0.06, 0.06)
    pts = [[(x - y * slant, y) for x, y in p] for p in pts]
    xs = [x for p in pts for x, _ in p]
    ys = [y for p in pts for _, y in p]
    pad = int(math.ceil(sw * 2)) + 3
    x0, y0 = min(xs) * xh - pad, min(ys) * xh - pad
    w = int(math.ceil(max(xs) * xh - x0 + pad))
    h = int(math.ceil(max(ys) * xh - y0 + pad))
    S = 8                                    # субпиксельная точность для cv2.polylines
    canvas = np.zeros((h, w), np.uint8)
    for p in pts:
        arr = np.array([[(x * xh - x0) * S, (y * xh - y0) * S] for x, y in p]).round().astype(np.int32)
        cv2.polylines(canvas, [arr], False, 255, max(1, int(round(sw))), cv2.LINE_AA, shift=3)
    a = cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), 0.5) * alpha
    t = trim(a)
    if t is None:
        return None
    img, ty, tx = t
    return img, int(round(y0 + ty)), int(round(x0 + tx))


def synth(ch, xh, sw, alpha, n=2):
    """Варианты символа из SYNTH, нарисованные «ручкой» (каждый чуть иначе)."""
    out = []
    for k in range(n):
        r = _stroke_img(SYNTH[ch], xh, sw, alpha, random.Random(_seed(ch, k)))
        if r:
            img, top, _ = r
            out.append({"char": ch, "img": img, "w": img.shape[1], "h": img.shape[0], "top": top, "prof": None,
                        "file": "synth"})
    return out


def _scaled(g, f, top):
    img = cv2.resize(g["img"], (max(1, round(g["w"] * f)), max(1, round(g["h"] * f))), interpolation=cv2.INTER_AREA)
    return dict(g, img=img, w=img.shape[1], h=img.shape[0], top=int(round(top)), prof=None)


def _with_strokes(g, paths, xh, sw, alpha, seed):
    """Буква почерка + дорисованные штрихи (координаты: x — в xh от левого края буквы, y — от строки)."""
    rng = random.Random(seed)
    extra = _stroke_img(paths, xh, sw, alpha, rng, jitter=0.02)
    if extra is None:
        return g
    e, etop, ex0 = extra
    top = min(g["top"], etop)
    bottom = max(g["top"] + g["h"], etop + e.shape[0])
    left = min(0, ex0)
    right = max(g["w"], ex0 + e.shape[1])
    out = np.zeros((bottom - top, right - left), np.float32)
    out[g["top"] - top:g["top"] - top + g["h"], -left:-left + g["w"]] = g["img"]
    ey, ex = etop - top, ex0 - left
    reg = out[ey:ey + e.shape[0], ex:ex + e.shape[1]]
    np.maximum(reg, e[:reg.shape[0], :reg.shape[1]], out=reg)
    t = trim(out)
    if t is None:
        return g
    img, y0, _ = t
    return dict(g, img=img, w=img.shape[1], h=img.shape[0], top=top + y0, prof=None)


def derive(g, how, xh, sw, alpha, k=0):
    """Новая буква из буквы почерка g."""
    if how == "sup":        # степень: меньше и выше строки (минус в степени короткий — его меньше уменьшаем)
        f = 0.9 if g["char"] in "-+" else 0.62
        return _scaled(g, f, g["top"] * f - (0.9 if g["char"] in "-+" else 0.78) * xh)
    if how == "sub":        # индекс: меньше и ниже
        return _scaled(g, 0.62, g["top"] * 0.62 + 0.32 * xh)
    if how in ("dash", "dash_long"):    # тире — растянутый дефис
        target = (1.1 if how == "dash" else 1.5) * xh
        f = max(1.0, target / max(1, g["w"]))
        img = np.clip(cv2.resize(g["img"], (max(1, round(g["w"] * f)), g["h"]), interpolation=cv2.INTER_CUBIC), 0, 1)
        ys = np.where(img > 0.3)[0]
        cy = (ys.min() + ys.max()) / 2 if ys.size else g["h"] / 2
        return dict(g, img=img, w=img.shape[1], top=int(round(-0.42 * xh - cy)), prof=None)
    if how == "mid":        # точка умножения — на середине строчных (по центру чернил, а не картинки)
        ys = np.where(g["img"] > 0.3)[0]
        cy = (ys.min() + ys.max()) / 2 if ys.size else g["h"] / 2
        return dict(g, top=int(round(-0.5 * xh - cy)), prof=None)
    w = g["w"] / xh
    seed = _seed(g["char"], how, k, g["w"], g["h"])
    if how == "tail_right":   # η = n с хвостом вниз справа
        return _with_strokes(g, [[(w - 0.12, -0.35), (w - 0.14, 0.2), (w - 0.18, 0.68)]], xh, sw, alpha, seed)
    if how == "tail_left":    # μ = u с хвостом вниз слева
        return _with_strokes(g, [[(0.12, -0.9), (0.1, 0.1), (0.06, 0.7)]], xh, sw, alpha, seed)
    if how == "phi":          # φ = о, перечёркнутая сверху вниз
        return _with_strokes(g, [[(w / 2 + 0.06, -1.55), (w / 2, -0.4), (w / 2 - 0.06, 0.65)]], xh, sw, alpha, seed)
    if how == "theta":        # θ = вытянутая о с чертой
        tall = _scaled(g, 1.0, g["top"])
        tall["img"] = cv2.resize(g["img"], (g["w"], int(g["h"] * 1.6)), interpolation=cv2.INTER_CUBIC)
        tall.update(h=tall["img"].shape[0], top=int(round(g["top"] + g["h"] - tall["img"].shape[0])))
        mid = (tall["top"] + tall["h"] / 2) / xh
        return _with_strokes(tall, [[(0.1, mid), (w - 0.1, mid)]], xh, sw, alpha, seed)
    return g
