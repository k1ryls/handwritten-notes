"""Сборка конспекта: текст -> рукописные символы на фото чистого листа."""
import contextlib
import json
import math
import os
import random
import re

import cv2
import numpy as np
from PIL import Image

from . import symbols, tasks
from .extract import INSET, SINGLE_STROKE, clean_alpha, imread_any, imwrite_any, trim
from .paper import auto_orient, detect_lines, plan_rows, preview_rows, row_offset

# Буквы без выносных элементов — по ним меряем высоту строчных (x-height) почерка.
XH_CHARS = set("аеиоснмпшacemnorsuvwxz")

# Если символа нет в шрифте — чем его заменить (похожие буквы кириллицы/латиницы и т.п.).
FALLBACK = {
    "ё": "е", "Ё": "Е", "й": "и", "Й": "И", "—": "-", "–": "-", "‑": "-", "−": "-",
    "“": "\"", "”": "\"", "„": "\"", "«": "\"", "»": "\"", "\"": "«", "’": "'", "‘": "'",
    "ʼ": "'", "`": "'", "×": "x", "·": ".", "№": "N",
    "і": "i", "І": "I", "ґ": "г", "Ґ": "Г", "ў": "у", "Ў": "У",
}
_LOOK = "аaеeоoрpсcуyхxАAВBЕEКKМMНHОOРPСCТTХX0О3З"
for _i in range(0, len(_LOOK), 2):
    FALLBACK.setdefault(_LOOK[_i], _LOOK[_i + 1])
    FALLBACK.setdefault(_LOOK[_i + 1], _LOOK[_i])
for _k, _v in symbols.FALLBACK_EXTRA.items():      # греческие буквы и знаки для физики
    FALLBACK.setdefault(_k, _v)

# Сетка высот (в высотах строчных относительно базовой линии) для расстановки букв по контуру.
YGRID = np.arange(-2.2, 1.6, 0.05)
KERN_GAP = 0.16   # минимальный зазор между чернилами соседних букв, в высотах строчных
SQUASH_MIN = 0.55  # насколько можно сжать хвост/верх буквы по вертикали, прежде чем уменьшать её целиком
TASK_LEFT_SIZE = 0.86   # в колонках «Дано» и «СІ» задачи пишут чуть мельче
REL_SIGNS = {"=", "≈", "<", ">", "≤", "≥", "≠", "+", "-", "–", "−", "→"}
NUM_WORD = re.compile(r"^[(−-]?\d[\d,.·⁰¹²³⁴⁵⁶⁷⁸⁹⁻]*$")
UNIT_WORD = re.compile(r"^[^\W\d_]{1,4}[⁰¹²³]?(?:[/·][^\W\d_]{1,4}[⁰¹²³]?)*[.,;:)]*$")
STEP_WORD = re.compile(r"^\d+[).]$")
OP_CHARS = "·/=+−×"
TIGHT = 0.5     # в формулах пробелы у «=» и между числом и единицей пишут уже обычных


class Tight(list):
    """Слово, перед которым в строке узкий пробел (см. TIGHT)."""


def _break_points(word):
    """Где можно перенести слитную формулу (после знака): сначала после «=», потом вне скобок,
    потом где угодно; в каждой группе — с конца, чтобы на строке уместилось побольше."""
    depth, eq, top, inner = 0, [], [], []
    for p, c in enumerate(word[:-1]):
        if c in "([":
            depth += 1
        elif c in ")]":
            depth = max(0, depth - 1)
        elif c in OP_CHARS and p > 0:
            (eq if c == "=" and depth == 0 else top if depth == 0 else inner).append(p)
    return eq[::-1] + top[::-1] + inner[::-1]

# Буквы, которые можно получить из других: є = отражённая э, ї = і с двумя точками.
DERIVED = {"є": ("э", "mirror"), "Є": ("Э", "mirror"), "ї": ("і", "two_dots"), "Ї": ("І", "two_dots"),
           **symbols.DERIVED_EXTRA}


def _mirror(g):
    return dict(g, img=g["img"][:, ::-1].copy(), prof=None)


def _two_dots(g):
    a = g["img"]
    n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.3).astype(np.uint8), connectivity=8)
    if n < 3:
        return g
    body = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    bt = st[body, cv2.CC_STAT_TOP]
    dots = [i for i in range(1, n) if i != body
            and st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] <= bt + 3
            and st[i, cv2.CC_STAT_AREA] < 0.4 * st[body, cv2.CC_STAT_AREA]]
    if not dots:
        return g
    d = dots[0]
    dm = (cv2.dilate((lab == d).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    dot = a * dm
    s = int(st[d, cv2.CC_STAT_WIDTH] * 0.9) + 4
    out = np.zeros((a.shape[0], a.shape[1] + 2 * s), np.float32)
    out[:, s:s + a.shape[1]] = a * ~dm
    out[:, 0:a.shape[1]] = np.maximum(out[:, 0:a.shape[1]], dot)
    out[:, 2 * s:] = np.maximum(out[:, 2 * s:], dot)
    t = trim(out, pad=3)
    if t is None:
        return g
    img, y0, _ = t
    return dict(g, img=img, w=img.shape[1], h=img.shape[0], top=g["top"] + y0, prof=None)


class HandFont:
    def __init__(self, font_dir):
        with open(os.path.join(font_dir, "font.json"), encoding="utf-8") as f:
            meta = json.load(f)
        geo = self._geometry(font_dir, meta)
        self.by_char = {}
        for g in meta["glyphs"]:
            path = os.path.join(font_dir, "glyphs", g["file"])
            if not os.path.exists(path):      # букву удалили вручную — пропускаем
                continue
            a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            g = dict(g, img=a)
            if g.get("clean", 0) < 2 and geo:
                g = self._repair(g, *geo)      # шрифт, собранный старой версией
                if g is None:
                    continue
            self.by_char.setdefault(g["char"], []).append(g)
        if not self.by_char:
            raise ValueError("В шрифте нет ни одного символа — сначала загрузите фото шаблона.")
        hs = [g["h"] for c, gl in self.by_char.items() if c in XH_CHARS for g in gl]
        self.xheight = float(np.median(hs)) if hs else meta.get("box_h", 250) * 0.25
        self.ink_rgb = meta.get("ink_rgb", [30, 40, 120])
        self.missing, self.cache = set(), {}
        self._fix_punct()
        self.stroke_w, self.ink_alpha = self._pen()
        dash = self.by_char.get("-")
        if dash and max(g["w"] for g in dash) < 0.5 * self.xheight:
            # дефис из шаблона вырезался точкой — «будь.який», «Гідростат.» — рисуем его ручкой
            self.by_char["-"] = [dict(g, char="-") for g in
                                 symbols.synth("‐", self.xheight, self.stroke_w, self.ink_alpha)]

    def _pen(self):
        """Толщина штриха ручки (px шаблона) и плотность чернил — для дорисованных символов
        и линий в задачах: ширина штриха ≈ 2·площадь / периметр."""
        ws, al = [], []
        for gl in self.by_char.values():
            for g in gl:
                m = (g["img"] > 0.4).astype(np.uint8)
                area = int(m.sum())
                if area < 30:
                    continue
                cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
                per = sum(cv2.arcLength(c, True) for c in cnts)
                if per > 0:
                    ws.append(2 * area / per)
                    al.append(float(np.median(g["img"][m > 0])))
        if not ws:
            return 0.07 * self.xheight, 0.9
        return float(np.median(ws)), float(np.median(al))

    def _fix_punct(self):
        """В пустой рамке запятую и точку часто пишут крупно — в тексте они тогда
        выглядят как скобка или «о». Приводим к обычному размеру относительно строчных."""
        xh = self.xheight
        for ch, max_h, new_h, top in ((",", 0.8, 0.6, -0.2), (".", 0.4, 0.28, None)):
            for g in self.by_char.get(ch, []):
                if g["h"] <= max_h * xh:
                    continue
                f = new_h * xh / g["h"]
                img = cv2.resize(g["img"], (max(1, round(g["w"] * f)), max(1, round(g["h"] * f))),
                                 interpolation=cv2.INTER_AREA)
                centre = g["top"] + g["h"] / 2
                g.update(img=img, w=img.shape[1], h=img.shape[0],
                         top=int(round(top * xh if top is not None else centre - img.shape[0] / 2)))
        # строчные без хвостов, вписанные в шаблон выше или ниже пунктира, ставим на линию
        for ch in XH_CHARS:
            for g in self.by_char.get(ch, []):
                bottom = g["top"] + g["h"]
                if bottom < -0.1 * xh or bottom > 0.2 * xh:
                    g["top"] = int(round(0.03 * xh - g["h"]))

    def profile(self, g):
        """Левый и правый край чернил символа по высоте (сетка YGRID, единицы шрифта).
        По ним буквы ставятся рядом «по контуру», а не по прямоугольникам: у наклонного
        почерка прямоугольники дают слишком большие дыры между буквами."""
        p = g.get("prof")
        if p is not None:
            return p
        a = g["img"] > 0.35
        h, w = a.shape
        any_ = a.any(axis=1)
        left = np.where(any_, a.argmax(axis=1), w).astype(float)
        right = np.where(any_, w - 1 - a[:, ::-1].argmax(axis=1), -1).astype(float)
        d = max(1, int(0.12 * self.xheight))
        L, R = np.full(len(YGRID), np.nan), np.full(len(YGRID), np.nan)
        for i, yg in enumerate(YGRID):
            r = int(round(yg * self.xheight - g["top"]))
            lo, hi = max(0, r - d), min(h, r + d + 1)
            if lo < hi and any_[lo:hi].any():
                L[i], R[i] = left[lo:hi].min(), right[lo:hi].max()
        g["prof"] = (L, R)
        return g["prof"]

    @staticmethod
    def _geometry(font_dir, meta):
        if "crop_w" in meta:
            return meta["crop_w"], meta["crop_h"], meta["crop_top"], meta["crop_bottom"]
        try:
            with open(os.path.join(font_dir, "layout.json"), encoding="utf-8") as f:
                cell = json.load(f)["pages"][0]["cells"][0]
        except (OSError, KeyError, IndexError):
            return None
        _, by, bw, bh = cell["box"]
        off = cell["baseline"] - by
        return bw - 2 * INSET, bh - 2 * INSET, INSET - off, bh - INSET - off

    @staticmethod
    def _repair(g, crop_w, crop_h, crop_top, crop_bottom):
        """Убирает из старых букв куски рамки и пятна, заново обрезает по чернилам."""
        a = g["img"]
        h, w = a.shape
        edges = {"top": 0 if g["top"] <= crop_top + 1 else None,
                 "bottom": h if g["top"] + h >= crop_bottom - 1 else None, "left": 0, "right": w}
        c = clean_alpha(a, edges, crop_w, crop_h, v_frac=0.3 if w >= crop_w - 2 else 0.75,
                        single=g["char"] in SINGLE_STROKE)
        t = trim(c) if c is not None else None
        if t is None or (t[0] > 0.5).sum() < 40:
            return None
        img, y0, _ = t
        return dict(g, img=img, w=img.shape[1], h=img.shape[0], top=g["top"] + y0)

    def variants(self, ch):
        if ch in self.cache:
            return self.cache[ch]
        res = self._lookup(ch, set())
        if res is None:
            self.missing.add(ch)
        self.cache[ch] = res
        return res

    def _lookup(self, ch, seen):
        queue = [ch]
        while queue:
            c = queue.pop(0)
            if c in seen:
                continue
            seen.add(c)
            if c in self.by_char:
                return self.by_char[c]
            if c in DERIVED:
                src, how = DERIVED[c]
                base = self._lookup(src, seen)
                if base:
                    if how == "mirror":
                        return [_mirror(g) for g in base]
                    if how == "two_dots":
                        return [_two_dots(g) for g in base]
                    return [dict(symbols.derive(g, how, self.xheight, self.stroke_w, self.ink_alpha, k), char=c)
                            for k, g in enumerate(base)]
            if c in symbols.SYNTH:
                return symbols.synth(c, self.xheight, self.stroke_w, self.ink_alpha)
            if c in FALLBACK:
                queue.append(FALLBACK[c])
            if c.swapcase() != c:
                queue.append(c.swapcase())
        return None


def _rotate(a, deg):
    h, w = a.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(a, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0), (nw - w) / 2, (nh - h) / 2


class Composer:
    """Пишет текст строка за строкой. Листов может быть несколько (например, правая и левая
    страница тетради): каждая следующая страница конспекта берёт следующий лист по очереди."""

    def __init__(self, font, papers, opts, rng, start=0, packer=None):
        """papers — фото листов [(имя, картинка, масштаб)] или готовые листы-словари
        (печать на настоящую тетрадь: строки уже размечены в мм, рисуем только чернила).
        packer(canvas) — чем заменить готовую страницу в self.pages (экономия памяти)."""
        self.f, self.o, self.rng, self.packer = font, opts, rng, packer
        if isinstance(papers, np.ndarray):
            papers = [("лист", papers, 1.0)]
        self.sheets = []
        for p in papers:
            if isinstance(p, dict):
                self.sheets.append(p)
                continue
            name, img, f = p
            info = detect_lines(img)
            rows, pitch = plan_rows(
                info, opts["cells_per_line"], opts["descender"], opts["baseline_lift"],
                opts["pitch_px"] * f, opts["top_px"] * f, opts["left_px"] * f, opts["right_px"] * f)
            if not rows:
                raise ValueError(f"Не удалось разметить строки на листе «{name}» — задайте шаг строк вручную.")
            self.sheets.append({"name": name, "img": img, "info": info, "rows": rows, "pitch": pitch})
        self.start = start % len(self.sheets)
        self.ink = np.array(opts["ink_rgb"] or font.ink_rgb, np.float32)[::-1] / 255.0  # BGR
        self.pages, self.page_sheets, self.used_pages = [], [], set()
        self._use_sheet(self.sheets[self.start])
        self._new_page()

    def _use_sheet(self, s):
        self.sheet, self.paper, self.info = s, s.get("img"), s.get("info")
        self.rows, self.pitch = s["rows"], s["pitch"]
        self.xh = self.o["size"] * self.pitch        # высота строчных букв на листе, px
        self.scale = self.xh / self.f.xheight        # шаблон -> лист

    def finish(self):
        """Упаковывает последнюю страницу (если задан packer)."""
        if self.packer and self.pages and isinstance(self.pages[-1], np.ndarray):
            self.pages[-1] = self.packer(self.pages[-1])

    # ---------- раскладка ----------
    def _new_page(self):
        self.finish()
        self._use_sheet(self.sheets[(self.start + len(self.pages)) % len(self.sheets)])
        if self.paper is not None:
            self.canvas = self.paper.astype(np.float32) / 255.0
        else:   # печать на настоящий лист: холст — только «сколько чернил» в каждой точке (0…1)
            self.canvas = np.zeros(self.sheet["shape"], np.float32)
        self.pages.append(self.canvas)
        self.page_sheets.append(self.sheet)
        self.row = -1
        self._next_row()

    def _next_row(self):
        self.row += 1
        if self.row >= len(self.rows):
            self._new_page()
            return
        j = self.o["jitter"]
        self.R = self.rows[self.row]
        self.x = self.R["left"] + self.rng.uniform(0, 0.15) * self.xh * j
        self.slope = self.rng.uniform(-1, 1) * 0.004 * j
        self.wave = (self.rng.uniform(0, 6.28), self.rng.uniform(0.5, 1.5))
        self.line_empty = True

    def _word_items(self, word):
        """Для каждой буквы заранее выбираем вариант, размер и отступ — чтобы ширина считалась точно.
        Размер и отступ хранятся относительно строки: слово, перешедшее на другой лист,
        само подстраивается под его линейку."""
        items, prev = [], None
        j, gap = self.o["jitter"], KERN_GAP + self.o["letter_spacing"]
        for ch in word:
            vs = self.f.variants(ch)
            if not vs:
                continue
            g = self.rng.choice([v for v in vs if v is not prev] or vs)
            k = 1 + self.rng.uniform(-1, 1) * 0.04 * j
            items.append((g, k, gap * (1 + self.rng.uniform(-0.4, 0.4) * j)))
            prev = g
        return items

    def _abs(self, items):
        """Относительные размеры букв -> пиксели текущего листа."""
        return [(g, k * self.scale, gap * self.xh) for g, k, gap in items]

    def _advance(self, a, b):
        """Сдвиг от левого края буквы a до левого края буквы b: ставим b так, чтобы
        ближайшие места их чернил были на расстоянии зазора (по контуру, а не по рамкам)."""
        (ga, ka, gap), (gb, kb, _) = a, b
        bbox = ga["w"] * ka + gap
        if not (ga["char"].isalnum() and gb["char"].isalnum()):
            return bbox          # кавычки, скобки, знаки — не подсовываем под соседнюю букву
        _, ra = self.f.profile(ga)
        lb, _ = self.f.profile(gb)
        ok = ~np.isnan(ra) & ~np.isnan(lb)
        if not ok.any():
            return bbox
        adv = float(np.max(ra[ok] * ka - lb[ok] * kb)) + gap
        return min(bbox, max(adv, 0.3 * ga["w"] * ka))

    def _layout(self, items):
        """x каждой буквы слова относительно его начала и полная ширина слова."""
        items = self._abs(items)
        xs = [0.0]
        for a, b in zip(items, items[1:]):
            xs.append(xs[-1] + self._advance(a, b))
        width = max(x + g["w"] * k for x, (g, k, _) in zip(xs, items))
        return xs, width

    def _width(self, items):
        return self._layout(items)[1]

    def paragraph(self, text):
        if not text.strip():
            if not self.line_empty:
                self._next_row()
            self._next_row()
            return
        if not self.line_empty:
            self._next_row()
        self.x += self.o["indent"] * self.xh
        for word in text.split():
            items = self._word_items(word)
            if not items:
                continue
            if not self.line_empty and self.x + self._width(items) > self.R["right"]:
                self._next_row()
            # слово длиннее строки — режем с переносом
            while self.x + self._width(items) > self.R["right"] and len(items) > 1:
                hy = self._word_items("-")
                n = len(items) - 1
                while n > 1 and self.x + self._width(items[:n] + hy) > self.R["right"]:
                    n -= 1
                self._draw_items(items[:n] + hy)
                items = items[n:]
                self._next_row()
            self._draw_items(items)
            self.x += self.o["word_spacing"] * self.xh * (1 + self.rng.uniform(-0.2, 0.2) * self.o["jitter"])
            self.line_empty = False

    # ---------- задача «Дано | СІ | Розв'язок» ----------
    @contextlib.contextmanager
    def _size(self, f):
        """Временно пишем мельче (в колонках «Дано» и «СІ»)."""
        xh, sc = self.xh, self.scale
        self.xh, self.scale = xh * f, sc * f
        try:
            yield
        finally:
            self.xh, self.scale = xh, sc

    def _text_width(self, text):
        sp = self.o["word_spacing"] * self.xh
        ws = [self._width(it) for it in (self._word_items(w) for w in text.split()) if it]
        return sum(ws) + sp * max(0, len(ws) - 1)

    def _wrap(self, text, width, indent=0.0):
        """Текст -> строки слов не шире width px (строки после первой — уже на indent).
        Слова (варианты букв) выбираются здесь же и потом рисуются ровно такими."""
        sp = self.o["word_spacing"] * self.xh * (1 + 0.2 * self.o["jitter"])
        rows, cur, cur_w = [], [], 0.0

        wfun = width if callable(width) else (lambda k: width)   # ширина может зависеть от номера строки

        def lim():
            return wfun(len(rows)) - (indent if rows else 0.0)
        # куски, которые не разрываем между строками: «x =» (знак остаётся в конце строки),
        # «39240 Па» (число со своей единицей), «1) Площа» (номер шага со словом)
        chunks = []
        for word in text.split():
            items = self._word_items(word)
            if not items:
                continue
            prev = chunks[-1][-1][0] if chunks else ""
            if chunks and (word in REL_SIGNS or (NUM_WORD.match(prev) and UNIT_WORD.match(word))
                           or (len(chunks[-1]) == 1 and STEP_WORD.match(prev))):
                chunks[-1].append((word, items))
            else:
                chunks.append([(word, items)])
        prev = ""
        for ch in chunks:
            wch = [self._width(it) for _, it in ch]
            cw = sum(wch) + sp * TIGHT * (len(wch) - 1)
            if cur and cur_w + sp + cw > lim() and cw <= wfun(len(rows) + 1) - indent:
                rows.append(cur)                         # кусок целиком на следующую строку
                cur, cur_w = [], 0.0
            for j, ((word, items), w) in enumerate(zip(ch, wch)):
                tight = bool(j) or prev in REL_SIGNS
                gap = sp * (TIGHT if tight else 1.0)
                prev = word
                if cur and cur_w + gap + w > lim():
                    rows.append(cur)
                    cur, cur_w = [], 0.0
                while w > lim():         # длинная формула — переносим после знака «·», «/», «=»…
                    cut = None
                    for p in _break_points(word):
                        it = self._word_items(word[:p + 1])
                        if self._width(it) <= lim():
                            cut = (p, it)
                            break
                    if cut is None:
                        break
                    rows.append([cut[1]])
                    word = word[cut[0] + 1:]
                    items = self._word_items(word)
                    w = self._width(items)
                while w > lim() and len(items) > 1:      # слово длиннее колонки — с переносом
                    hy = self._word_items("-")
                    n = len(items) - 1
                    while n > 1 and self._width(items[:n] + hy) > lim():
                        n -= 1
                    rows.append([items[:n] + hy])
                    items = items[n:]
                    w = self._width(items)
                cur_w = w if not cur else cur_w + gap + w
                cur.append(Tight(items) if cur and tight else items)
        if cur:
            rows.append(cur)
        return rows or [[]]

    def _draw_words(self, words, x_left, x_right, top=None):
        """Одна строка колонки: слова между x_left и x_right; чернила не выходят за колонку."""
        R0, j = self.R, self.o["jitter"]
        pad = 0.25 * self.xh
        self.R = dict(R0, left=x_left, right=x_right, clip_l=max(R0["clip_l"], x_left - pad),
                      clip_r=min(R0["clip_r"], x_right + pad))
        if top is not None:
            self.R["top"] = max(R0["top"], top)
        self.x = x_left + self.rng.uniform(0, 0.1) * self.xh * j
        for k, items in enumerate(words):
            if k:
                f = TIGHT if isinstance(items, Tight) else 1.0
                self.x += self.o["word_spacing"] * self.xh * f * (1 + self.rng.uniform(-0.2, 0.2) * j)
            self._draw_items(items)
        self.R = R0

    def _pen_line(self, x0, y0, x1, y1, lim=None):
        """Линия ручкой по линейке: ровная, но живая — чуть «дышит» нажим и толщина."""
        sw = max(1.5, self.f.stroke_w * self.scale * self.rng.uniform(0.9, 1.05))
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1:
            return
        n = max(3, int(L / (0.6 * self.xh)))
        nx, ny = -(y1 - y0) / L, (x1 - x0) / L
        amp = 0.025 * self.xh * self.o["jitter"]
        k = np.convolve(np.array([self.rng.uniform(-1, 1) for _ in range(n + 4)]), np.ones(5) / 5, "valid")
        t = np.linspace(0, 1, n)
        bend = self.rng.uniform(-1, 1) * 0.03 * self.xh * self.o["jitter"]   # линейка чуть повёрнута
        off = k[:n] * amp * 2.2 + bend * np.sin(np.pi * t)
        xs, ys = x0 + (x1 - x0) * t + nx * off, y0 + (y1 - y0) * t + ny * off
        pad = int(math.ceil(sw * 2)) + 3
        bx, by = int(math.floor(xs.min())) - pad, int(math.floor(ys.min())) - pad
        w, h = int(math.ceil(xs.max())) + pad - bx, int(math.ceil(ys.max())) + pad - by
        a = np.zeros((h, w), np.uint8)
        pts = np.stack([(xs - bx) * 8, (ys - by) * 8], axis=1).round().astype(np.int32)
        cv2.polylines(a, [pts], False, 255, int(round(sw)), cv2.LINE_AA, shift=3)
        a = cv2.GaussianBlur(a.astype(np.float32) / 255.0, (0, 0), 0.6)
        a *= self.f.ink_alpha * self.rng.uniform(0.85, 0.97)
        self._blend(a, bx, by, lim=lim)

    def task(self, t):
        """Задача: слева «Дано» (перевод в СІ — там же: «d = 40 см = 0,4 м»), под чертой — что
        найти; одна линия, справа «Розв'язок» с шагами и «Відповідь». Когда «Дано» кончилось,
        решение продолжается на всю ширину строки — место не пропадает."""
        if not self.line_empty:
            self._next_row()
        R = self.R
        W0, pad, xh = R["right"] - R["left"], 0.6 * self.xh, self.xh
        small = TASK_LEFT_SIZE
        # перевод в СІ пишется тут же: «d = 40 см = 0,4 м», а если не влезает — строкой ниже «= 0,4 м»
        lines = [t.heads["given"]] + [g for g, _ in t.given] + ["= " + s for _, s in t.given if s] + t.unknown
        with self._size(small):                  # в «Дано» пишут чуть мельче
            lword = max(self._text_width(w) for x in lines for w in x.split())
            # раскладываем «Дано» в колонку шириной до 40 % строки (слово или число не разрываем)…
            cap = max(0.4 * W0, min(lword * 1.04 + 1.7 * pad, 0.45 * W0)) - 1.5 * pad
            left, lind = [self._wrap(t.heads["given"], cap)[0]], [0.0]      # строки и их отступы
            for g, si in t.given:
                one = self._wrap(g + " = " + si, cap) if si else None
                if one is not None and len(one) == 1:
                    left += one
                    lind += [0.0]
                    continue
                rows = self._wrap(g, cap, indent=0.8 * xh)
                left += rows
                lind += [0.0] + [0.8 * xh] * (len(rows) - 1)
                if si:
                    rows = self._wrap("= " + si, cap - 0.8 * xh)
                    left += rows
                    lind += [0.8 * xh] * len(rows)
            line_after = len(left)               # под последней строкой «Дано» — черта
            for u in t.unknown:
                rows = self._wrap(u, cap)
                left += rows
                lind += [0.0] * len(rows)
            # …а линию ставим сразу за самой длинной строкой: справа больше места для решения
            sp = self.o["word_spacing"] * self.xh * (1 + 0.2 * self.o["jitter"])
            used = max(ind + sum(self._width(it) for it in row)
                       + sum(sp * (TIGHT if isinstance(it, Tight) else 1.0) for it in row[1:])
                       for row, ind in zip(left, lind) if row)
        wd = max(used + 1.5 * pad + 0.12 * xh, 0.22 * W0)
        n_left = len(left)

        def width_at(r):                         # рядом с «Дано» — правая часть, ниже — вся строка
            return (W0 - wd - 1.5 * pad) if r < n_left else (W0 - 0.3 * pad)

        right, indents = [self._wrap(t.heads["sol"], width_at(0))[0]], [0.0]
        for s in t.steps:
            m = re.match(r"^\s*(\d+\s*[).])\s+", s)
            ind = self._text_width(m.group(1)) + self.o["word_spacing"] * xh if m else 0.0
            rr = self._wrap(s, lambda k, r0=len(right): width_at(r0 + k), indent=ind)
            right += rr
            indents += [0.0] + [ind] * (len(rr) - 1)
        if t.answer:
            ar = self._wrap(t.heads["ans"] + " " + t.answer, lambda k, r0=len(right): width_at(r0 + k))
            right += ar
            indents += [0.0] * len(ar)
        n = max(n_left, len(right))
        # на новую страницу — только если тут не влезает даже начало «Дано» (место не пропадает)
        need = min(n, n_left + 1, 4)
        if self.row > 0 and need > len(self.rows) - self.row and need <= len(self.rows):
            self._new_page()

        seg = None

        def flush():
            if not seg or not seg["rows"]:
                return
            first, last = seg["rows"][0], seg["rows"][-1]
            lim = (min(r["clip_l"] for r in seg["rows"]), max(r["clip_r"] for r in seg["rows"]))
            x = seg["x"]
            ya = first["top"] + row_offset(first, x) - 0.1 * self.pitch
            yb = last["bottom"] + row_offset(last, x) + 0.05 * self.pitch
            self._pen_line(x, ya, x + self.rng.uniform(-0.3, 0.3) * pad * 0.3, yb, lim)
            if seg["hline"] is not None:
                y, x0 = seg["hline"]
                self._pen_line(x0, y, x, y + self.rng.uniform(-0.05, 0.05) * self.pitch, lim)

        for i in range(n):
            if i:
                if self.row + 1 >= len(self.rows):
                    flush()
                    seg = None
                self._next_row()
            R = self.R
            xa = R["left"] + wd                  # где линия между «Дано» и «Розв'язок»
            if i < n_left and seg is None:       # начало задачи или «Дано» перешло на новую страницу
                seg = {"rows": [], "x": xa, "hline": None}
            if i < n_left:
                top = None
                if i == line_after and seg["hline"] is not None:
                    top = seg["hline"][0] + 0.04 * self.pitch    # «p – ?» не задевает черту
                if left[i]:
                    with self._size(small):
                        self._draw_words(left[i], R["left"] + lind[i], xa - pad, top)
            if i < len(right) and right[i]:
                x0 = xa + pad if i < n_left else R["left"]
                self._draw_words(right[i], x0 + indents[i], R["right"])
            if i < n_left:
                seg["rows"].append(R)
                if i == line_after - 1:
                    y = R["base"] + row_offset(R, xa) + 0.5 * self.pitch
                    seg["hline"] = (y, R["left"] - 0.4 * xh)
                if i == n_left - 1:              # «Дано» кончилось — линию дальше не ведём
                    flush()
                    seg = None
        flush()
        self.line_empty = False

    # ---------- отрисовка ----------
    def _draw_items(self, items):
        xs, width = self._layout(items)
        x0 = self.x
        for x, (g, k, _) in zip(xs, self._abs(items)):
            self.x = x0 + x
            self._draw_glyph(g, k)
        self.x = x0 + width
        self.line_empty = False

    def _draw_glyph(self, g, k):
        """Рисует символ строго внутри полосы строки. Возвращает фактический масштаб."""
        R, j = self.R, self.o["jitter"]
        dx = self.x - R["left"]
        # строка идёт вдоль линейки на фото (наклон/изгиб листа), полоса строки — вместе с ней
        off = row_offset(R, self.x + g["w"] * k / 2)
        top_b, bot_b = R["top"] + off, R["bottom"] + off
        base = R["base"] + off + self.slope * dx
        base += math.sin(self.wave[0] + dx / (self.xh * 6 * self.wave[1])) * 0.04 * self.xh * j
        base += self.rng.uniform(-1, 1) * 0.04 * self.xh * j
        base = min(max(base, top_b + 1), bot_b - 1)
        # Не влезает по высоте: часть над линией и хвост под линией сжимаем по вертикали
        # отдельно — сама буква остаётся того же размера, что и остальные. Уменьшаем букву
        # целиком, только если одного сжатия мало.
        img, top = g["img"], g["top"]
        up_need = -top * k if top < 0 else 0.0
        dn_need = (top + g["h"]) * k
        s_up = (base - top_b) / up_need if up_need > 0 else 1e9
        s_dn = (bot_b - base) / dn_need if dn_need > 0 else 1e9
        u = max(0.05, min(1.0, s_up / SQUASH_MIN, s_dn / SQUASH_MIN))
        k *= u
        a_up, a_dn = min(1.0, s_up / u), min(1.0, s_dn / u)
        w = max(1, round(g["w"] * k))
        r0 = int(np.clip(-top, 0, img.shape[0]))          # строка базовой линии в картинке буквы
        parts = []
        for part, a_v in ((img[:r0], a_up), (img[r0:], a_dn)):
            ph = round(part.shape[0] * k * a_v)
            if part.shape[0] and ph > 0:
                parts.append(cv2.resize(part, (w, ph), interpolation=cv2.INTER_AREA if k * a_v < 1
                                        else cv2.INTER_CUBIC))
        if not parts:
            return k
        a = np.vstack(parts)
        top_px = top * k * (a_up if top < 0 else a_dn)
        # буквы наклоняем вместе с линейкой
        tilt = -math.degrees(math.atan(row_offset(R, self.x + w) - row_offset(R, self.x))
                             / max(w, 1)) if R.get("curve") is not None else 0.0
        a, ox, oy = _rotate(a, tilt + self.rng.uniform(-2, 2) * j)
        a = cv2.GaussianBlur(a, (0, 0), 0.6) * self.rng.uniform(0.86, 1.0)
        x0 = int(round(self.x - ox))
        y0 = int(round(base + top_px - oy))
        y0 = int(min(max(y0, top_b - oy), bot_b - a.shape[0] + oy))
        self._blend(a, x0, y0)
        return k

    def _blend(self, a, x0, y0, lim=None):
        """«Умножение», как ручка на бумаге. За красную линию чернила не попадают никогда.
        lim — свои границы по x (для линий задачи), иначе — границы текущей строки."""
        H, W = self.canvas.shape[:2]
        h, w = a.shape
        cl, cr = lim or (self.R["clip_l"], self.R["clip_r"])
        xa, xb = max(0, x0, int(math.ceil(cl))), min(W, x0 + w, int(cr))
        ya, yb = max(0, y0), min(H, y0 + h)
        if xa >= xb or ya >= yb:
            return
        a = np.clip(a[ya - y0:yb - y0, xa - x0:xb - x0], 0, 1)
        reg = self.canvas[ya:yb, xa:xb]
        if reg.ndim == 2:          # только чернила: покрытие складывается как у ручки
            reg += a * (1 - reg)
        else:
            reg *= 1 - a[..., None] * (1 - self.ink)
        self.used_pages.add(len(self.pages) - 1)


DEFAULTS = dict(size=0.36, letter_spacing=-0.03, word_spacing=1.1, indent=2.0, jitter=1.0,
                descender=0.32, baseline_lift=0.0, cells_per_line=2, pitch_px=0, top_px=0,
                left_px=0, right_px=0, ink_rgb=None, seed=None)
MIN_PAPER_W = 2000     # маленькие фото листа увеличиваем, иначе буквы выходят «квадратными»


def read_text(path):
    for enc in ("utf-8-sig", "cp1251"):
        try:
            with open(path, encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            pass
    raise ValueError("Не удалось прочитать текст (нужна кодировка UTF-8 или Windows-1251).")


IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def list_sheets(path):
    """Папка -> все фото листов в ней по порядку имён (1_…, 2_…, 10_…); файл -> [файл]."""
    if isinstance(path, (list, tuple)):
        return list(path)
    if os.path.isdir(path):
        files = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(IMG_EXT)]
        return sorted(files, key=lambda p: [int(t) if t.isdigit() else t.lower()
                                            for t in re.split(r"(\d+)", os.path.basename(p))])
    return [path]


def _load_sheet(path, log):
    name = os.path.basename(path)
    paper, angle = auto_orient(imread_any(path))
    if angle:
        log(f"«{name}»: лист снят боком — повёрнут на {abs(angle)}°, чтобы строки шли горизонтально.")
    f = 1.0
    if paper.shape[1] < MIN_PAPER_W:
        f = MIN_PAPER_W / paper.shape[1]
        log(f"«{name}»: фото листа маленькое ({paper.shape[1]}×{paper.shape[0]}) — увеличено в {f:.1f} раза. "
            f"Для лучшего вида снимите лист в хорошем качестве.")
        paper = cv2.resize(paper, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return name, paper, f


def render_text(text, font_dir, paper_path, out_dir, log=print, start_sheet=1, **opts):
    """paper_path — фото листа, папка с листами или список фото. Страницы конспекта берут
    листы по очереди (1, 2, …, снова 1); start_sheet — с какого листа начать (с 1)."""
    o = dict(DEFAULTS, **{k: v for k, v in opts.items() if v is not None})
    rng = random.Random(o["seed"])
    font = HandFont(font_dir)
    files = list_sheets(paper_path)
    if not files:
        raise ValueError("В папке листов нет ни одного фото (jpg, png…).")
    comp = Composer(font, [_load_sheet(p, log) for p in files], o, rng, start=int(start_sheet) - 1)
    kinds = {"lined": "линейка", "grid": "клетка", "plain": "без линий"}
    for s in comp.sheets:
        W = s["img"].shape[1]
        sides = ["слева" if (xt + xb) / 2 < W / 2 else "справа" for xt, xb in s["info"]["red"]]
        red = f", красная линия {' и '.join(sides)} — текст за неё не заходит" if sides else ""
        log(f"«{s['name']}»: {kinds[s['info']['kind']]}, строк {len(s['rows'])}, шаг {s['pitch']:.0f} px{red}.")

    tasks.write(comp, text)      # абзацы и задачи «Дано | Розв'язок»
    # пустые страницы в конце (например, от пустых строк в конце текста) не сохраняем
    while len(comp.pages) > 1 and len(comp.pages) - 1 not in comp.used_pages:
        comp.pages.pop()
        comp.page_sheets.pop()

    os.makedirs(out_dir, exist_ok=True)
    for old in os.listdir(out_dir):
        if old.startswith("_lines_preview") and old.endswith(".jpg"):
            os.remove(os.path.join(out_dir, old))
    for i, s in enumerate(comp.sheets, 1):
        imwrite_any(os.path.join(out_dir, f"_lines_preview_{i}.jpg"), preview_rows(s["img"], s["rows"]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    if len(comp.sheets) > 1:
        log("Листы по страницам: " + ", ".join(f"стр. {i} — «{s['name']}»"
                                                for i, s in enumerate(comp.page_sheets, 1)))
        last = next(i for i, s in enumerate(comp.sheets) if s is comp.page_sheets[-1])
        nxt = (last + 1) % len(comp.sheets) + 1
        log(f"Следующий конспект, чтобы продолжить по очереди, начните с листа № {nxt}.")
    paths, pil = [], []
    for i, page in enumerate(comp.pages, 1):
        img = (np.clip(page, 0, 1) * 255).astype(np.uint8)
        p = os.path.join(out_dir, f"page_{i:02d}.jpg")
        imwrite_any(p, img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        paths.append(p)
        pil.append(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    # старые страницы от прошлых запусков удаляем, чтобы не путались
    k = len(paths) + 1
    while os.path.exists(os.path.join(out_dir, f"page_{k:02d}.jpg")):
        os.remove(os.path.join(out_dir, f"page_{k:02d}.jpg"))
        k += 1
    pil[0].save(os.path.join(out_dir, "konspekt.pdf"), save_all=True, append_images=pil[1:])
    if font.missing:
        log("Нет в шрифте (пропущены): " + " ".join(sorted(font.missing)))
    if len(paths) > 1:
        log(f"Готово: {len(paths)} стр. — page_01.jpg … page_{len(paths):02d}.jpg, "
            f"и все вместе в konspekt.pdf → {out_dir}")
    else:
        log(f"Готово: 1 стр. → {out_dir}")
    return paths
