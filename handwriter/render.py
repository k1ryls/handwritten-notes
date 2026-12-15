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
from .extract import (INSET, SINGLE_STROKE, clean_alpha, expand_pdfs, frame_like, imread_any,
                      imwrite_any, thin_edge, trim)
from .paper import auto_orient, detect_lines, plan_rows, preview_rows, row_offset

# Буквы без выносных элементов — по ним меряем высоту строчных (x-height) почерка.
XH_CHARS = set("аеиоснмпшacemnorsuvwxz")
# буквы с хвостом вниз (в прописи): их низ не на линии строки
DESC_CHARS = set("рудфзщцДЦЩУgjpqyf")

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


class Struck(list):
    """Зачёркнутое слово (ошибка, которую «рука» заметила и зачеркнула)."""


STRUCK = "\x02"            # метка зачёркнутого слова в тексте
PENCIL_RGB = (70, 70, 78)  # графит простого карандаша
UNDER1, UNDER2 = "\x03", "\x04"   # метки подчёркнутого слова (одной и двумя чертами)
MARKS = STRUCK + UNDER1 + UNDER2
# единицы измерения: «кг/м³», «м/с²», «км/год» пишут строкой, а «m/V», «F₁/S₁» — дробью
UNITS = set("""мм см дм м км г кг т мг с хв год ч мин сут л мл Н кН МН Па кПа МПа ГПа Дж кДж МДж
Вт кВт МВт В кВ мВ А мА Ом кОм Кл Гц кГц МГц Ф Тл Вб Гн К моль рад °С °C % об""".split())


def is_unit(word):
    """Слово — единица или сочетание единиц: «кг/м³», «Н·м», «м/с²»."""
    parts = re.split(r"[/·]", re.sub(r"[.,;:)]+$", "", word.lstrip("(")))
    return all(re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+$", "", p) in UNITS for p in parts)


FRAC_PART = r"(?:\([^()]*\)|[^/()\s=·]+(?:·[^/()\s=·]+)*)"
FRAC = re.compile(rf"^({FRAC_PART})/(\([^()]*\)|[^/()\s=·]+)((?:·\S*)?[.,;:]?)$")
CYR_WORD = re.compile(r"[а-яёіїєґА-ЯЁІЇЄҐ]{3,}")


class Marked(list):
    """Слово с пометкой (подчёркнуто)."""


class Frac(list):
    """Дробь столбиком: числитель над чертой, знаменатель под ней, потом хвост («·H», «.»)."""


def underline_marks(words):
    """«_слово_» и «_несколько слов_» — подчеркнуть, «__…__» — двумя чертами."""
    out, on = [], 0
    for w in words:
        if not on and w.startswith("__") and len(w) > 2:
            on, w = 2, w[2:]
        elif not on and w.startswith("_") and len(w) > 1:
            on, w = 1, w[1:]
        cur, m = on, re.match(r"^(.*?[^_])(__?)([.,;:!?»)]*)$", w)
        if on and m:
            w, on = m.group(1) + m.group(3), 0
        out.append(((UNDER1 if cur == 1 else UNDER2) + w) if cur else w)
    return out
WORD_CORE = re.compile(r"^([^\W\d_]{4,})([.,;:!?»)]*)$")
# какую букву по ошибке пишут вместо какой (похожие по начертанию или по звуку)
SIMILAR = {"а": "о", "о": "а", "е": "и", "и": "ен", "н": "и", "т": "п", "п": "т", "л": "м", "м": "л",
           "с": "е", "і": "и", "р": "н", "к": "х", "в": "б", "б": "в", "д": "б", "з": "э", "ш": "щ",
           "щ": "ш", "у": "ц", "я": "а", "ц": "у", "ч": "у", "ж": "з", "a": "o", "o": "a", "e": "i"}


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
            g = self._strip_frame(dict(g, img=a), meta.get("crop_top"))
            if g is None:
                continue
            if g.get("clean", 0) < 2 and geo:
                g = self._repair(g, *geo)      # шрифт, собранный старой версией
                if g is None:
                    continue
                g = self._strip_frame(g, meta.get("crop_top"))   # починка могла снова захватить край клетки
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

    @staticmethod
    def _strip_frame(g, crop_top=None):
        """Убирает из буквы то, что не писали рукой: бледную рамку клетки (у «/» выходило «Т»),
        печатные подписи шаблона в верхних углах, соринки вдали от буквы."""
        a = g["img"]
        n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.15).astype(np.uint8), connectivity=8)
        if n <= 2:
            return g
        H, W = a.shape
        bi = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        big = st[bi, cv2.CC_STAT_AREA]
        bx, by, bw, bh = st[bi][:4]

        def gap(i):            # расстояние от кусочка до самой буквы (по рамкам), px
            x, y, w, h = st[i][:4]
            return max(bx - (x + w), x - (bx + bw), by - (y + h), y - (by + bh), 0)
        drop = [i for i in range(1, n)
                if frame_like(a[lab == i], *st[i][:4], W, H)
                or (st[i, cv2.CC_STAT_AREA] * 3 <= big and thin_edge(*st[i][:5], W, H))
                or (st[i, cv2.CC_STAT_AREA] * 10 <= big and gap(i) > 40)    # соринка вдали от буквы
                or (crop_top is not None and st[i, cv2.CC_STAT_AREA] * 3 <= big     # подпись клетки:
                    and g["top"] + st[i, cv2.CC_STAT_TOP] <= crop_top + 45           # в самом верху,
                    and (st[i, 0] + st[i, 2] <= bx or st[i, 0] >= bx + bw))]          # сбоку от буквы
        # край клетки (часто пунктир, слипшийся в линию): тонкий, намного выше буквы, сбоку от неё
        # (у «c» выходила палочка «|» перед словом)
        drop += [i for i in range(1, n) if i != bi and i not in drop
                 and st[i, 2] <= 8 and st[i, 3] >= max(1.6 * bh, 40)
                 and (st[i, 0] + st[i, 2] <= bx or st[i, 0] >= bx + bw)]
        if not drop or len(drop) == n - 1:
            return g
        a = a * ~np.isin(lab, drop)
        t = trim(a, pad=3)
        if t is None:
            return g
        img, y0, x0 = t
        return dict(g, img=img, w=img.shape[1], h=img.shape[0], top=g["top"] + y0, prof=None)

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
        # буквы и цифры без хвостов, вписанные в шаблон выше или ниже пунктира, ставим на линию
        # (иначе такая «т» в тексте подпрыгивает над строкой)
        for ch, gl in self.by_char.items():
            if not (ch.isalpha() or ch in "0123456789") or ch in DESC_CHARS or not ch.isprintable():
                continue
            lo, hi = (-0.1, 0.2) if ch in XH_CHARS else (-0.15, 0.25)
            for g in gl:
                bottom = g["top"] + g["h"]
                if bottom < lo * xh or bottom > hi * xh:
                    g["top"] = int(round(0.03 * xh - g["h"]))
        # строчные с хвостом вниз, вписанные в шаблон целиком над пунктиром: хвост поднимался
        # в строку, «g» выглядела как «9». Ставим тело буквы на строку, хвост — вниз.
        for ch in "gjpqyрузщц":
            for g in self.by_char.get(ch, []):
                if g["top"] + g["h"] < 0.25 * xh and g["h"] > 1.2 * xh:
                    g["top"] = int(round(-1.02 * xh))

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
        # «рука»: размер, наклон, нажим, плотность и отступ слева медленно гуляют по тексту
        self.hand = dict(size=0.0, gap=0.0, slant=0.0, ink=0.0, margin=0.0)
        self._since_mistake = 10
        self._traced = False
        self._frac_ok = True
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
        self.pencil_bgr = np.array(PENCIL_RGB, np.float32)[::-1] / 255.0
        self.pcanvas = None                          # карандаш (только при печати на тетрадь)
        self.pages, self.page_sheets, self.used_pages = [], [], set()
        self._numbered = set()
        self._use_sheet(self.sheets[self.start])
        self._new_page()

    def _use_sheet(self, s):
        self.sheet, self.paper, self.info = s, s.get("img"), s.get("info")
        self.rows, self.pitch = s["rows"], s["pitch"]
        self.xh = self.o["size"] * self.pitch        # высота строчных букв на листе, px
        self.scale = self.xh / self.f.xheight        # шаблон -> лист

    def _page_number(self):
        """Номер страницы тетради внизу во внешнем углу, мельче текста, как пишут от руки."""
        pn = self.o.get("page_numbers")
        num = self.sheet.get("num")
        if not pn or not num or not self.pages or len(self.pages) in self._numbered:
            return
        self._numbered.add(len(self.pages))
        n = pn["offset"] + len(self.pages) - 1
        label = str(n % pn["per"] + 1 if pn.get("per") else n + 1)
        R0, x0, slope, used, traced = self.R, self.x, self.slope, set(self.used_pages), self._traced
        with self._size(0.75):
            items = self._word_items(label)
            w = self._width(items)
            self.R = dict(base=num["base"], top=num["base"] - 2.2 * self.xh, bottom=num["base"] + 0.6 * self.xh,
                          left=num["x0"], right=num["x1"], clip_l=num["clip_l"], clip_r=num["clip_r"], curve=None)
            room = num["x1"] - num["x0"] - w
            # во внешнем углу, но не по линейке: чуть ближе или дальше от края
            f = self.rng.uniform(0.55, 0.9) if num["outer"] == "right" else self.rng.uniform(0.1, 0.45)
            self.x, self.slope, self._traced = num["x0"] + max(0.0, room) * f, self.rng.uniform(-0.02, 0.02), False
            self._draw_items(items)
        self.R, self.x, self.slope, self.used_pages, self._traced = R0, x0, slope, used, traced

    def finish(self):
        """Упаковывает последнюю страницу (если задан packer)."""
        self._page_number()
        if self.packer and self.pages and isinstance(self.pages[-1], np.ndarray):
            self.pages[-1] = self.packer(self.pages[-1], self.pcanvas)
            self.pcanvas = None

    # ---------- раскладка ----------
    def _new_page(self):
        self.finish()
        self._use_sheet(self.sheets[(self.start + len(self.pages)) % len(self.sheets)])
        if self.paper is not None:
            self.canvas = self.paper.astype(np.float32) / 255.0
        else:   # печать на настоящий лист: холст — только «сколько чернил» в каждой точке (0…1)
            self.canvas = np.zeros(self.sheet["shape"], np.float32)
        self.pcanvas = None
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
        # строки начинаются не по линейке: край текста слева плавно «гуляет»
        m = self._drift("margin", 0.8, 0.07)
        self.x = self.R["left"] + max(0.0, 0.07 + m + self.rng.uniform(0, 0.06)) * self.xh * j
        # строки чуть «ползут» вверх к концу, как у живой руки
        self.slope = (self.rng.uniform(-1, 1) * 0.004 - 0.003 * self.o.get("drift", 1.0)) * j
        self.wave = (self.rng.uniform(0, 6.28), self.rng.uniform(0.5, 1.5))
        self.line_empty = True

    def _drift(self, key, rho, sigma):
        """Медленно меняющаяся черта почерка (случайное блуждание, которое тянется к нулю)."""
        d = self.o.get("drift", 1.0)
        v = rho * self.hand[key] + math.sqrt(1 - rho * rho) * sigma * d * self.rng.gauss(0, 1)
        self.hand[key] = max(-2.5 * sigma * d, min(2.5 * sigma * d, v)) if d > 0 else 0.0
        return self.hand[key]

    def _word_items(self, word):
        """Для каждой буквы заранее выбираем вариант, размер и отступ — чтобы ширина считалась точно.
        Размер и отступ хранятся относительно строки: слово, перешедшее на другой лист,
        само подстраивается под его линейку."""
        struck = word.startswith(STRUCK)
        under = 1 if word.startswith(UNDER1) else 2 if word.startswith(UNDER2) else 0
        word = word.lstrip(MARKS)
        unit = is_unit(word)                     # «кг/м³» — строкой, «m/V», «F₁/S₁» — дробью
        m = FRAC.match(word) if self._frac_ok and not unit else None
        if m and not CYR_WORD.search(m.group(1) + m.group(2)):
            f = Frac(self._word_items(m.group(1).strip("()") if m.group(1).startswith("(") and
                                      m.group(1).endswith(")") else m.group(1)))
            f.num = [(g, k * 0.62, gap * 0.62) for g, k, gap in f]
            f.den = [(g, k * 0.62, gap * 0.62) for g, k, gap in self._word_items(m.group(2).strip("()"))]
            f.tail = self._word_items(m.group(3)) if m.group(3) else []
            f.under = under
            return f
        # от слова к слову почерк чуть меняется: то крупнее, то мельче, то теснее
        size = 1 + self._drift("size", 0.93, 0.05)
        dgap = self._drift("gap", 0.93, 0.03)
        self._drift("slant", 0.95, 0.045)
        self._drift("ink", 0.9, 0.06)
        items, prev = [], None
        j, gap = self.o["jitter"], KERN_GAP + self.o["letter_spacing"] + dgap
        for ch in word:
            vs = self.f.variants(ch)
            if not vs:
                continue
            g = self._pick(vs, prev)
            k = size * (1 + self.rng.uniform(-1, 1) * 0.04 * j)
            items.append((g, k, gap * (1 + self.rng.uniform(-0.4, 0.4) * j)))
            prev = g
        if struck and items:
            return Struck(items)
        if under and items:
            items = Marked(items)
            items.under = under
        return items

    # ---------- случайные ошибки с зачёркиванием ----------
    def _add_mistakes(self, words):
        """Иногда «рука» ошибается: перед словом вставляется зачёркнутая ошибка.
        Формулы, числа и короткие слова не трогаем; первое слово абзаца тоже."""
        rate = self.o.get("mistakes", 0) or 0
        if rate <= 0:
            return words
        # в среднем rate ошибок на 100 слов, но не подряд: после ошибки пауза ≈ треть интервала;
        # подходит примерно 60 % слов (без формул, чисел и коротких)
        interval = 100.0 / rate
        gap = 0.35 * interval
        p = min(1.0, 1.0 / (0.6 * (interval - gap)))
        out = []
        for i, w in enumerate(words):
            self._since_mistake += 1
            m = WORD_CORE.match(w)
            if i and m and self._since_mistake > gap and self.rng.random() < p:
                frag = self._mistake(m.group(1), words[i + 1] if i + 1 < len(words) else "")
                if frag and all(self.f.variants(c) for c in frag):
                    out.append(STRUCK + frag)
                    self._since_mistake = 0
            out.append(w)
        return out

    def _mistake(self, core, nxt):
        """Какую ошибку сделать в слове core: не дописал, опечатка или забежал вперёд."""
        r, n = self.rng.random(), len(core)
        if r < 0.45:                                         # начал, понял, что не то
            return core[:self.rng.randint(2, max(2, n - 2))]
        if r < 0.82:                                         # опечатка — заметил сразу
            i = self.rng.randint(1, n - 2)
            tail = core[i + 2:i + 2 + self.rng.randint(0, 2)]
            if self.rng.random() < 0.45 and core[i].lower() != core[i + 1].lower():
                return core[:i] + core[i + 1] + core[i] + tail        # переставил буквы
            alts = [a for a in SIMILAR.get(core[i].lower(), "") if self.f.variants(a)]
            if alts:
                a = self.rng.choice(alts)
                return core[:i] + (a.upper() if core[i].isupper() else a) + core[i + 1:i + 1 + len(tail)]
            return core[:i + 1]
        m = WORD_CORE.match(nxt) or re.match(r"^([^\W\d_]{3,})", nxt)   # написал следующее слово
        return m.group(1)[:self.rng.randint(2, 3)] if m else core[:2]

    def _strike(self, x0, x1):
        """Зачёркивает написанное от x0 до x1: одной чертой, двумя или заштриховывает."""
        R, xh = self.R, self.xh
        lim = (R["clip_l"], R["clip_r"])

        def y_at(x, h):                                      # h — высота над строкой, в xh
            return R["base"] + row_offset(R, x) + self.slope * (x - R["left"]) - h * xh
        a = x0 - self.rng.uniform(0.05, 0.25) * xh
        b = x1 + self.rng.uniform(0.05, 0.3) * xh
        r = self.rng.random()
        if r < 0.6:                                          # одна черта, чуть наискось
            self._pen_line(a, y_at(a, self.rng.uniform(0.3, 0.6)), b, y_at(b, self.rng.uniform(0.3, 0.65)), lim)
        elif r < 0.85:                                       # две черты
            for h in (self.rng.uniform(0.22, 0.38), self.rng.uniform(0.58, 0.75)):
                self._pen_line(a, y_at(a, h + self.rng.uniform(-0.06, 0.06)),
                               b, y_at(b, h + self.rng.uniform(-0.06, 0.06)), lim)
        else:                                                # закрашено: туда-обратно частым зигзагом
            n = max(4, int((b - a) / (0.14 * xh)))
            pts = []
            for rev in (False, True):
                for i in (range(n, -1, -1) if rev else range(n + 1)):
                    lo = (i + rev) % 2 == 0
                    h = self.rng.uniform(0.0, 0.25) if lo else self.rng.uniform(0.65, 0.95)
                    x = a + (b - a) * i / n + self.rng.uniform(-0.08, 0.08) * xh
                    pts.append((x, y_at(x, h)))
            for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
                self._pen_line(xa, ya, xb, yb, lim)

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

    def _pick(self, vs, prev):
        """Вариант буквы: не тот же, что только что, и с частотой из настройки «Частота вариантов»
        (например «5 5 1 5 5» — третий, обведённый, вариант встречается в 5 раз реже)."""
        cand = [v for v in vs if v is not prev] or vs
        vw = self.o.get("variant_weights")
        if not vw:
            return self.rng.choice(cand)
        w = [vw[v["variant"]] if v.get("variant", -1) in range(len(vw)) else 1.0 for v in cand]
        if sum(w) <= 0:
            return self.rng.choice(cand)
        return self.rng.choices(cand, weights=w)[0]

    def _frac_w(self, f):
        wb = max(self._width(f.num), self._width(f.den)) + 0.3 * self.xh
        return wb, wb + (self._width(f.tail) + 0.08 * self.xh if f.tail else 0.0)

    def _layout(self, items):
        """x каждой буквы слова относительно его начала и полная ширина слова."""
        if isinstance(items, Frac):
            return [0.0], self._frac_w(items)[1]
        items = self._abs(items)
        xs = [0.0]
        for a, b in zip(items, items[1:]):
            xs.append(xs[-1] + self._advance(a, b))
        width = max(x + g["w"] * k for x, (g, k, _) in zip(xs, items))
        return xs, width

    def _width(self, items):
        return self._layout(items)[1]

    def paragraph(self, text, indent=True):
        if not text.strip():
            if not self.line_empty:
                self._next_row()
            self._next_row()
            return
        if not self.line_empty:
            self._next_row()
        if indent:
            self.x += self.o["indent"] * self.xh
        words = text.split()
        # «Термін — це …»: термин часто подчёркивают
        d = re.match(r"^(\S+(?:\s+\S+){0,3})\s+[—–-]\s+(?:це|это)\b", text.strip())
        if d and "_" not in text and self.rng.random() < 0.5:
            k = len(d.group(1).split())
            words = ["_" + words[0]] + words[1:k] if k > 1 else words[:1]
            words[k - 1] = (words[k - 1] if k > 1 else "_" + words[0].lstrip("_")) + "_"
            words += text.split()[k:]
        words = underline_marks(words)
        if len(words) >= 6 and re.search(r"[.!?:;]", text):    # в заголовках не ошибаемся
            words = self._add_mistakes(words)
        for word in words:
            items = self._word_items(word)
            if not items:
                continue
            w = self._width(items)
            if not self.line_empty and self.x + w > self.R["right"]:
                # у поля слово часто не переносят, а «впихивают» — буквы теснее и мельче
                room = self.R["clip_r"] - 0.2 * self.xh - self.x
                if (type(items) is list and room / w >= 0.8 and self.rng.random() < 0.45
                        * self.o.get("drift", 1.0)):
                    f = room / w
                    items = [(g, k * f, gap * f) for g, k, gap in items]
                else:
                    self._next_row()
            # слово длиннее строки — режем с переносом
            while (self.x + self._width(items) > self.R["clip_r"] - 0.2 * self.xh and len(items) > 1
                   and not isinstance(items, Frac)):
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
            prev = chunks[-1][-1][0].lstrip(MARKS) if chunks else ""
            bare = word.lstrip(MARKS)
            if chunks and (bare in REL_SIGNS or (NUM_WORD.match(prev) and UNIT_WORD.match(bare))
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
                tight = (bool(j) or prev in REL_SIGNS) and not word.startswith(STRUCK)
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
                if cur and tight and not isinstance(items, Frac):
                    t_items = Tight(items)
                    t_items.under = getattr(items, "under", 0)
                    items = t_items
                cur.append(items)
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

    def _hand_line(self, x0, y0, x1, y1, lim=None, tool=None, again=True):
        """Линия от руки без линейки: чуть изогнута, нажим меняется, к концам тоньше.
        Карандашом (по умолчанию в задачах) — серая, зернистая, светлее ручки."""
        tool = tool or self.o.get("task_lines", "pencil")
        pencil = tool == "pencil"
        j, xh = self.o["jitter"], self.xh
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1:
            return
        n = max(8, int(L / (0.25 * xh)))
        t = np.linspace(0, 1, n)
        nx, ny = -(y1 - y0) / L, (x1 - x0) / L

        def smooth(k):
            v = np.array([self.rng.gauss(0, 1) for _ in range(n + 2 * k)])
            return np.convolve(v, np.ones(2 * k + 1) / (2 * k + 1), "valid")[:n]
        bend = self.rng.uniform(-1, 1) * min(0.3, 0.015 * L / xh) * xh * j        # рука ведёт дугой
        cyc = self.rng.uniform(0.5, 1.4) * L / (9 * xh)                          # медленная «волна»
        off = (bend * np.sin(np.pi * t)
               + self.rng.uniform(0.015, 0.045) * xh * j * np.sin(2 * np.pi * cyc * t + self.rng.uniform(0, 6.3))
               + smooth(3) * 0.03 * xh * j)
        xs, ys = x0 + (x1 - x0) * t + nx * off, y0 + (y1 - y0) * t + ny * off
        press = np.clip(0.8 + 0.5 * smooth(4), 0.45, 1.0)                        # нажим
        d = t * L
        press *= np.clip(np.minimum(d / (0.6 * xh), (L - d) / (0.4 * xh)), 0.25, 1.0) ** 0.6   # концы
        sw = max(1.5, self.f.stroke_w * self.scale * (0.9 if pencil else 1.0) * self.rng.uniform(0.9, 1.08))
        pad = int(math.ceil(sw * 2)) + 3
        bx, by = int(math.floor(xs.min())) - pad, int(math.floor(ys.min())) - pad
        w, h = int(math.ceil(xs.max())) + pad - bx, int(math.ceil(ys.max())) + pad - by
        a = np.zeros((h, w), np.uint8)
        P = np.stack([(xs - bx) * 8, (ys - by) * 8], axis=1).round().astype(np.int32)
        for i in range(n - 1):
            v = int(round(255 * (press[i] + press[i + 1]) / 2))
            cv2.line(a, tuple(P[i]), tuple(P[i + 1]), v, int(round(sw)), cv2.LINE_AA, shift=3)
        a = cv2.GaussianBlur(a.astype(np.float32) / 255.0, (0, 0), 0.6)
        if pencil:      # графит ложится на «зубчики» бумаги — неровно, с просветами
            g = np.random.default_rng(self.rng.getrandbits(32)).random(a.shape).astype(np.float32)
            g = cv2.GaussianBlur(g, (0, 0), max(0.6, sw * 0.12))
            g = (g - g.mean()) / (g.std() + 1e-6)
            a = np.clip(a * 1.6, 0, 1) * np.clip(0.85 + 0.25 * g, 0.35, 1.0) * 0.85 * self.rng.uniform(0.9, 1.05)
        else:
            a *= self.f.ink_alpha * self.rng.uniform(0.85, 0.97)
        self._blend(a, bx, by, lim=lim, tool="pencil" if pencil else "ink")
        if again and pencil and self.rng.random() < 0.3:     # карандашом часто проводят ещё раз
            k0, k1 = self.rng.uniform(0, 0.3), self.rng.uniform(0.6, 1.0)
            e = self.rng.uniform(-1, 1) * 0.05 * xh
            self._hand_line(x0 + (x1 - x0) * k0 + nx * e, y0 + (y1 - y0) * k0 + ny * e,
                            x0 + (x1 - x0) * k1 + nx * e, y0 + (y1 - y0) * k1 + ny * e, lim, tool, again=False)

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
        self._frac_ok = False                    # в «Дано» единицы «кг/м³» — строкой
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
        self._frac_ok = True

        def width_at(r):                         # рядом с «Дано» — правая часть, ниже — вся строка
            return (W0 - wd - 1.5 * pad) if r < n_left else (W0 - 0.3 * pad)

        right, indents = [self._wrap(t.heads["sol"], width_at(0))[0]], [0.0]
        for s in t.steps:
            m = re.match(r"^\s*(\d+\s*[).])\s+", s)
            ind = self._text_width(m.group(1)) + self.o["word_spacing"] * xh if m else 0.0
            s = " ".join(underline_marks(s.split()))
            if len(s.split()) >= 4:
                s = " ".join(self._add_mistakes(s.split()))
            rr = self._wrap(s, lambda k, r0=len(right): width_at(r0 + k), indent=ind)
            right += rr
            indents += [0.0] + [ind] * (len(rr) - 1)
        if t.answer:
            ar = self._wrap(t.heads["ans"] + " " + self._mark_answer(t.answer), lambda k, r0=len(right): width_at(r0 + k))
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
            x, j = seg["x"], self.o["jitter"]
            # как в тетради: от руки, чуть наискось, начало и конец «где получилось»
            ya = first["top"] + row_offset(first, x) - self.rng.uniform(0.0, 0.3) * self.pitch
            yb = last["bottom"] + row_offset(last, x) + self.rng.uniform(-0.05, 0.35) * self.pitch
            self._hand_line(x, ya, x + self.rng.uniform(-0.4, 0.4) * xh * j, yb, lim)
            if seg["hline"] is not None:
                # черта под «Дано» начинается у края и заходит за вертикальную линию
                y, x0 = seg["hline"]
                x0 += self.rng.uniform(0.0, 0.5) * xh
                x1 = x + self.rng.uniform(0.3, 1.5) * xh
                self._hand_line(x0, y, x1, y + self.rng.uniform(-0.12, 0.12) * self.pitch * j, lim)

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
        if isinstance(items, Frac):
            return self._draw_frac(items)
        xs, width = self._layout(items)
        x0 = self.x
        # иногда слово целиком обводят ещё раз (поправили или выделили)
        self._traced = self.rng.random() < 0.025 * self.o.get("drift", 1.0) and not isinstance(items, Struck)
        for x, (g, k, _) in zip(xs, self._abs(items)):
            self.x = x0 + x
            self._draw_glyph(g, k)
        self.x = x0 + width
        self.line_empty = False
        self._traced = False
        if isinstance(items, Struck):
            self._strike(x0, x0 + width)
        self._underline_word(x0, x0 + width, getattr(items, "under", 0))

    def _underline_word(self, x0, x1, n):
        """Подчёркнутые подряд слова — одной чертой, без разрывов между словами."""
        prev = getattr(self, "_ul_prev", None)
        if not n:
            self._ul_prev = None
            return
        if prev and prev[1] == n and prev[2] is self.R and 0 < x0 - prev[0] < 3 * self.xh:
            x0 = prev[0]
        self._underline(x0, x1, n)
        self._ul_prev = (x1, n, self.R)

    def _mark_answer(self, ans):
        """Итог в ответе часто подчёркивают (иногда двумя чертами): «p ≈ _3,92 кПа_»."""
        if "_" in ans or self.rng.random() > 0.6:
            return " ".join(underline_marks(ans.split()))
        mark = "__" if self.rng.random() < 0.3 else "_"
        out = []
        for seg in re.split(r"(;\s*)", ans):
            m = re.match(r"^(.*[=≈]\s+)(\S.*?)([.;]?)$", seg)
            out.append(f"{m.group(1)}{mark}{m.group(2)}{mark}{m.group(3)}" if m else seg)
        return " ".join(underline_marks("".join(out).split()))

    def _underline(self, x0, x1, n=1):
        """Подчёркивание от руки: чуть кривое, с небольшим заходом вправо."""
        R, xh = self.R, self.xh
        lim = (R["clip_l"], R["clip_r"])
        x1 += self.rng.uniform(0.1, 0.8) * self.o["word_spacing"] * xh
        for i in range(n):
            h = 0.22 + 0.22 * i + self.rng.uniform(-0.04, 0.04)

            def y(x):
                return R["base"] + row_offset(R, x) + self.slope * (x - R["left"]) + h * xh
            a = x0 - self.rng.uniform(0.0, 0.2) * xh
            self._hand_line(a, y(a), x1, y(x1) + self.rng.uniform(-0.08, 0.08) * xh, lim, tool="pen")

    def _draw_frac(self, f):
        """Дробь столбиком в одной строке: числитель и знаменатель мельче, черта ручкой."""
        R0, xh, x0 = self.R, self.xh, self.x
        wb, wt = self._frac_w(f)
        for part, dy in ((f.num, -0.98), (f.den, 0.42)):
            self.R = dict(R0, base=R0["base"] + dy * xh, curve_base=R0.get("curve_base", R0["base"]))
            self.x = x0 + (wb - self._width(part)) / 2
            self._draw_items(part)
        self.R = R0
        y = R0["base"] + row_offset(R0, x0 + wb / 2) + self.slope * (x0 - R0["left"]) - 0.72 * xh
        self._hand_line(x0 + 0.05 * xh, y, x0 + wb, y + self.rng.uniform(-0.06, 0.06) * xh,
                        (R0["clip_l"], R0["clip_r"]), tool="pen")
        self.x = x0 + wb
        if f.tail:
            self.x += 0.08 * xh
            self._draw_items(f.tail)
        self._underline_word(x0, x0 + wt, f.under)
        self.x = x0 + wt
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
        x_shift = 0.0
        sl = self.hand["slant"] * j
        if abs(sl) > 0.005:                  # наклон почерка гуляет: сдвиг по x, растущий кверху
            hh, ww = a.shape
            rb = -top_px                     # строка базовой линии в картинке
            off = -min(sl * rb, sl * (rb - hh))
            M = np.float32([[1, -sl, sl * rb + off], [0, 1, 0]])
            a = cv2.warpAffine(a, M, (ww + int(math.ceil(abs(sl) * hh)) + 2, hh), flags=cv2.INTER_LINEAR,
                               borderValue=0)
            x_shift = off
        # буквы наклоняем вместе с линейкой
        tilt = -math.degrees(math.atan(row_offset(R, self.x + w) - row_offset(R, self.x))
                             / max(w, 1)) if R.get("curve") is not None else 0.0
        a, ox, oy = _rotate(a, tilt + self.rng.uniform(-2, 2) * j)
        a = cv2.GaussianBlur(a, (0, 0), 0.6) * self.rng.uniform(0.86, 1.0) * (1 + self.hand["ink"])
        x0 = int(round(self.x - ox - x_shift))
        y0 = int(round(base + top_px - oy))
        y0 = int(min(max(y0, top_b - oy), bot_b - a.shape[0] + oy))
        self._blend(a, x0, y0)
        dr = self.o.get("drift", 1.0)
        if self._traced or self.rng.random() < 0.012 * dr:
            # «наведённая» буква: обвели ещё раз, чуть мимо — темнее и толще, с двойным краем
            e = 0.04 * self.xh
            self._blend(a * self.rng.uniform(0.75, 0.95), x0 + int(round(self.rng.uniform(-e, e))),
                        y0 + int(round(self.rng.uniform(-e, e))))
        return k

    def _blend(self, a, x0, y0, lim=None, tool="ink"):
        """«Умножение», как ручка на бумаге. За красную линию чернила не попадают никогда.
        lim — свои границы по x (для линий задачи), иначе — границы текущей строки.
        tool="pencil" — карандаш (на фото серым, при печати — в свой слой)."""
        H, W = self.canvas.shape[:2]
        h, w = a.shape
        cl, cr = lim or (self.R["clip_l"], self.R["clip_r"])
        xa, xb = max(0, x0, int(math.ceil(cl))), min(W, x0 + w, int(cr))
        ya, yb = max(0, y0), min(H, y0 + h)
        if xa >= xb or ya >= yb:
            return
        a = np.clip(a[ya - y0:yb - y0, xa - x0:xb - x0], 0, 1)
        canvas = self.canvas
        if tool == "pencil" and canvas.ndim == 2:
            if self.pcanvas is None:
                self.pcanvas = np.zeros_like(canvas)
            canvas = self.pcanvas
        reg = canvas[ya:yb, xa:xb]
        if reg.ndim == 2:          # только чернила: покрытие складывается как у ручки
            reg += a * (1 - reg)
        else:
            reg *= 1 - a[..., None] * (1 - (self.pencil_bgr if tool == "pencil" else self.ink))
        self.used_pages.add(len(self.pages) - 1)


DEFAULTS = dict(size=0.36, letter_spacing=-0.03, word_spacing=1.1, indent=2.0, jitter=1.0, mistakes=1.0, drift=1.0, task_lines="pencil",
                variant_weights=None,   # частота вариантов 1, 2, 3… каждой буквы; None — поровну
                descender=0.32, baseline_lift=0.0, cells_per_line=2, pitch_px=0, top_px=0,
                left_px=0, right_px=0, ink_rgb=None, seed=None)
MIN_PAPER_W = 2000     # маленькие фото листа увеличиваем, иначе буквы выходят «квадратными»


def parse_weights(text):
    """«5 5 1 5 5» -> [5.0, 5.0, 1.0, 5.0, 5.0]; пусто -> None (все варианты поровну)."""
    parts = re.split(r"[\s,;]+", (text or "").strip())
    if not parts or parts == [""]:
        return None
    w = [float(x.replace(",", ".")) for x in parts]
    if any(x < 0 for x in w):
        raise ValueError("частота не может быть отрицательной")
    return w


def read_text(path):
    for enc in ("utf-8-sig", "cp1251"):
        try:
            with open(path, encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            pass
    raise ValueError("Не удалось прочитать текст (нужна кодировка UTF-8 или Windows-1251).")


IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".pdf")


def list_sheets(path):
    """Папка -> все фото листов в ней по порядку имён (1_…, 2_…, 10_…); файл -> [файл].
    PDF раскладывается на страницы: каждая страница — отдельный лист."""
    if isinstance(path, (list, tuple)):
        return expand_pdfs(list(path))
    if os.path.isdir(path):
        files = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(IMG_EXT)]
        return expand_pdfs(sorted(files, key=lambda p: [int(t) if t.isdigit() else t.lower()
                                                        for t in re.split(r"(\d+)", os.path.basename(p))]))
    return expand_pdfs([path])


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
