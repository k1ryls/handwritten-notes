"""Печать конспекта на НАСТОЯЩИЕ листы тетради.

Клетки (или линейки) и красное поле уже напечатаны на бумаге тетради, поэтому принтер
печатает только «чернила» — почерк синим цветом. Страница размечается в миллиметрах,
а пробный лист со шкалами показывает, насколько принтер сдвигает печать относительно
клеток и поля; эти поправки учитываются при печати конспекта.
"""
import json
import math
import os
import random
import zlib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import tasks
from .extract import imwrite_any
from .render import DEFAULTS, PENCIL_RGB, Composer, HandFont

PT_PER_MM = 72 / 25.4
RED_SAFE = 1.5     # мм: ближе этого к красной линии чернила не попадают никогда
PREVIEW_DPI = 150

# Цвета «ручки» для печати (RGB). Принтер передаёт цвет не так, как экран, поэтому на пробном
# листе печатаются все образцы — выберите номер, похожий на вашу ручку.
INK_CHOICES = {
    1: (30, 50, 150),    # обычная синяя шариковая
    2: (20, 38, 120),    # тёмно-синяя
    3: (40, 72, 185),    # светлее
    4: (15, 60, 215),    # яркая, как гелевая
    5: (58, 44, 140),    # синяя с фиолетовым
    6: (25, 30, 85),     # почти чёрная синяя
}

PRINT_DEFAULTS = dict(
    fmt="leaf",                  # leaf — отдельные листы; bifolio — двойные листы (собрать тетрадь обратно)
    ruling="grid",               # grid — клетка; lined — линейка
    page_w=165.0, page_h=205.0,  # одна страница тетради, мм
    cell=5.0,                    # клетка, мм
    line_step=8.0,               # шаг линеек, мм (тетрадь в линейку)
    margin=20.0,                 # от внешнего края страницы до красной линии, мм (0 — поля нет)
    inner=8.0, top=12.0, bottom=8.0,   # отступы текста: от корешка, сверху, снизу, мм
    notebook_sheets=0,           # листов в тетради для двойных листов; 0 — столько, сколько нужно конспекту
    start_page=1,                # с какой страницы тетради начать — для двойных листов
    dpi=600,
    front_dx=0.0, front_dy=0.0, back_dx=0.0, back_dy=0.0,   # поправки по пробному листу, мм
    back_rot180=False,           # оборот печатается вверх ногами — переворачиваем заранее
    feed_rotate=True,            # двойной лист подаётся короткой стороной (205 × 330): влезает в A4-принтер
    page_numbers=True,           # номер страницы внизу во внешнем углу (вашим почерком)
    ink_choice=1,                # номер цвета из INK_CHOICES (0 — цвет со скана / выбранный вручную)
)


# ---------------- настройки ----------------
def load_settings(path):
    s = dict(PRINT_DEFAULTS)
    try:
        with open(path, encoding="utf-8") as f:
            s.update({k: v for k, v in json.load(f).items() if k in PRINT_DEFAULTS})
    except (OSError, ValueError):
        pass
    return s


def save_settings(path, s):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: s[k] for k in PRINT_DEFAULTS if k in s}, f, ensure_ascii=False, indent=1)


def ruling_step(spec):
    """Шаг разметки бумаги, мм: клетка или расстояние между линейками."""
    return float(spec["cell"] if spec["ruling"] == "grid" else spec["line_step"])


def wrap_shift(v, step):
    """Сдвиг по высоте нужен только с точностью до одной клетки: линии повторяются."""
    return (v + step / 2) % step - step / 2


def apply_readings(spec, side, ruler=None, vernier=None):
    """Показания пробного листа -> поправки. ruler — число на шкале, где её пересекла красная
    линия (мм, + = вправо); vernier — номер черточки, которая легла точно на линию клетки."""
    if ruler is not None:
        spec[f"{side}_dx"] = round(float(spec[f"{side}_dx"]) + float(ruler), 2)
    if vernier is not None:
        spec[f"{side}_dy"] = round(wrap_shift(float(spec[f"{side}_dy"]) + 0.5 * float(vernier),
                                              ruling_step(spec)), 2)
    return spec


def pick_ink(spec, font_ink, picked=None):
    c = int(spec.get("ink_choice", 1))
    if c in INK_CHOICES:
        return tuple(INK_CHOICES[c])
    return tuple(picked or font_ink)


# ---------------- разметка страницы в мм ----------------
def _red_x(spec, kind):
    """x красной линии на странице, мм от левого края; None — поля нет.
    recto — правая страница разворота (корешок слева, поле справа), verso — левая (наоборот)."""
    m = float(spec["margin"])
    if m <= 0:
        return None
    return float(spec["page_w"]) - m if kind == "recto" else m


def page_sheet(spec, o, kind):
    """«Лист» для Composer: строки по настоящим клеткам страницы, в пикселях печати."""
    ppm = spec["dpi"] / 25.4
    W, H = float(spec["page_w"]), float(spec["page_h"])
    step = ruling_step(spec)
    k = max(1, int(o["cells_per_line"])) if spec["ruling"] == "grid" else 1
    pitch = step * k
    desc, lift = o["descender"], o["baseline_lift"] * pitch
    red, edge, gap = _red_x(spec, kind), float(spec["inner"]), 0.35 * pitch
    if kind == "recto":
        left, clip_l = edge, 4.0
        right, clip_r = (red - gap, red - RED_SAFE) if red else (W - edge, W - 4.0)
    else:
        right, clip_r = W - edge, W - 4.0
        left, clip_l = (red + gap, red + RED_SAFE) if red else (edge, 4.0)
    if right - left < 3 * pitch:
        raise ValueError("Слишком узкая строка: проверьте ширину страницы, поле и отступы.")
    rows, n = [], 1
    while True:
        base = n * step - lift
        top_b, bot_b = base - (1 - desc - 0.03) * pitch, base + (desc - 0.03) * pitch
        if bot_b > H - float(spec["bottom"]):
            break
        if top_b >= float(spec["top"]):
            rows.append(dict(base=base * ppm, top=top_b * ppm, bottom=bot_b * ppm, left=left * ppm,
                             right=right * ppm, clip_l=clip_l * ppm, clip_r=clip_r * ppm, curve=None))
            n += k
        else:
            n += 1
    if not rows:
        raise ValueError("На странице не помещается ни одной строки — проверьте размеры и отступы.")
    # номер страницы: внизу, во внешнем углу — посреди полосы поля (или у края, если поля нет);
    # не ближе 4.5 мм к краю листа: ближе принтер часто не печатает
    if kind == "recto":
        nx0, nx1 = (red + 2, W - 5) if red else (W - 20, W - 5)
    else:
        nx0, nx1 = (5, red - 2) if red else (5, 20)
    num = dict(base=(H - max(4.5, 0.5 * float(spec["bottom"]))) * ppm, x0=nx0 * ppm, x1=nx1 * ppm,
               clip_l=max(0.0, nx0 - 2) * ppm, clip_r=min(W, nx1 + 2) * ppm, outer="right" if kind == "recto" else "left")
    return {"name": kind, "kind": kind, "img": None, "info": None, "rows": rows, "pitch": pitch * ppm,
            "shape": (int(round(H * ppm)), int(round(W * ppm))), "num": num}


# ---------------- PDF точно в миллиметрах ----------------
class PdfWriter:
    """Маленький PDF: каждая страница — одна картинка ровно своего размера в мм,
    чтобы при печати «100% / фактический размер» всё легло куда задумано."""

    def __init__(self, path):
        self.f = open(path, "wb")
        self.f.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        self.offsets, self.page_ids, self.next_id = {}, [], 3   # 1 — каталог, 2 — список страниц

    def _obj(self, body, stream=None, oid=None):
        if oid is None:
            oid, self.next_id = self.next_id, self.next_id + 1
        self.offsets[oid] = self.f.tell()
        self.f.write(b"%d 0 obj\n" % oid + body)
        if stream is not None:
            self.f.write(b"\nstream\n" + stream + b"\nendstream")
        self.f.write(b"\nendobj\n")
        return oid

    def add_page(self, data, w, h, w_mm, h_mm, colorspace):
        """data — пиксели, сжатые zlib (8 бит на канал)."""
        img = self._obj(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace %s "
                        b"/BitsPerComponent 8 /Filter /FlateDecode /Length %d >>"
                        % (w, h, colorspace, len(data)), data)
        wp, hp = w_mm * PT_PER_MM, h_mm * PT_PER_MM
        content = b"q %.3f 0 0 %.3f 0 0 cm /Im0 Do Q" % (wp, hp)
        c = self._obj(b"<< /Length %d >>" % len(content), content)
        self.page_ids.append(self._obj(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.3f %.3f] "
            b"/Resources << /XObject << /Im0 %d 0 R >> >> /Contents %d 0 R >>" % (wp, hp, img, c)))

    def close(self):
        kids = b" ".join(b"%d 0 R" % i for i in self.page_ids)
        self._obj(b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(self.page_ids)), oid=2)
        self._obj(b"<< /Type /Catalog /Pages 2 0 R "
                  b"/ViewerPreferences << /PrintScaling /None /PickTrayByPDFSize true >> >>", oid=1)
        xref, n = self.f.tell(), self.next_id
        self.f.write(b"xref\n0 %d\n0000000000 65535 f \n" % n)
        for i in range(1, n):
            self.f.write(b"%010d 00000 n \n" % self.offsets[i])
        self.f.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (n, xref))
        self.f.close()


def palette(rgb, pencil=PENCIL_RGB):
    """Код пикселя -> цвет: 0…127 — сколько чернил ручки, 128…255 — сколько карандаша.
    0 — белая бумага (принтер ничего не печатает)."""
    v = np.arange(128, dtype=np.float64)[:, None] / 127.0
    ramp = [255 - v * (255 - np.array(c, np.float64)[None, :]) for c in (rgb, pencil)]
    return np.round(np.vstack(ramp)).astype(np.uint8)


def ink_colorspace(rgb):
    return b"[/Indexed /DeviceRGB 255 <" + palette(rgb).tobytes().hex().encode() + b">]"


# ---------------- страницы в памяти ----------------
def _pack(canvas, pencil=None):
    """Готовая страница (покрытие чернилами 0…1 и карандашом) -> коды палитры, сжатые zlib:
    на 600 dpi страница весит десятки мегабайт, а сжатая почти пустая бумага — пару мегабайт.
    Где ручка поверх карандаша — видна ручка."""
    u = np.round(np.clip(canvas, 0, 1) * 127).astype(np.uint8)
    if pencil is not None:
        q = np.round(np.clip(pencil, 0, 1) * 127).astype(np.uint8)
        top = (q > 0) & (u.astype(np.float32) < q * 0.8)
        u[top] = 128 + q[top]
    return (zlib.compress(u.tobytes(), 1), u.shape)


def _unpack(p):
    data, shape = p
    return np.frombuffer(zlib.decompress(data), np.uint8).reshape(shape)


def _shift(a, dx, dy):
    """Сдвиг картинки на (dx, dy) пикселей, освободившееся место — пустая бумага
    (покрытие чернилами 0 или белый цвет у цветной картинки)."""
    out = np.full_like(a, 255 if a.ndim == 3 else 0)
    H, W = a.shape[:2]
    xs, xd = (0, dx) if dx >= 0 else (-dx, 0)
    ys, yd = (0, dy) if dy >= 0 else (-dy, 0)
    w, h = W - abs(dx), H - abs(dy)
    if w > 0 and h > 0:
        out[yd:yd + h, xd:xd + w] = a[ys:ys + h, xs:xs + w]
    return out


def _place(img, spec, side):
    """Поправки пробного листа и переворот оборота — к готовой стороне листа."""
    ppm = spec["dpi"] / 25.4
    img = _shift(img, int(round(float(spec[f"{side}_dx"]) * ppm)), int(round(float(spec[f"{side}_dy"]) * ppm)))
    if side == "back" and spec["back_rot180"]:
        img = img[::-1, ::-1]
    return np.ascontiguousarray(img)


# ---------------- превью ----------------
def _paper_bg(spec, kind, shape):
    """Нарисованный тетрадный лист для превью (BGR, 0…1)."""
    H, W = shape
    ppm = PREVIEW_DPI / 25.4
    bg = np.full((H, W, 3), (0.975, 0.98, 0.98), np.float32)
    col = np.array((0.86, 0.76, 0.62), np.float32)          # голубоватые клетки
    step = ruling_step(spec)
    for i in range(1, int(spec["page_h"] / step) + 1):
        y = int(round(i * step * ppm))
        if y < H:
            bg[y] = col
    if spec["ruling"] == "grid":
        for i in range(1, int(spec["page_w"] / step) + 1):
            x = int(round(i * step * ppm))
            if x < W:
                bg[:, x] = col
    red = _red_x(spec, kind)
    if red is not None:
        x = int(round(red * ppm))
        bg[:, max(0, x - 1):x + 1] = (0.45, 0.35, 0.9)
    return bg


def _preview(codes, spec, kind, ink):
    f = PREVIEW_DPI / spec["dpi"]
    col = palette(ink)[:, ::-1][codes]                       # коды -> цвет (BGR), потом уменьшаем
    c = cv2.resize(col, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    bg = _paper_bg(spec, kind, c.shape[:2])
    return (np.clip(bg * c, 0, 1) * 255).astype(np.uint8)


def _feed(img, spec, w_mm, h_mm):
    """Двойной лист 330 × 205 мм кладём в принтер короткой стороной вперёд (205 × 330):
    такая ширина влезает в обычный A4-принтер, нужна только длина бумаги до 330 мм."""
    if spec["fmt"] == "bifolio" and spec.get("feed_rotate", True):
        return np.ascontiguousarray(np.rot90(img, -1)), h_mm, w_mm
    return img, w_mm, h_mm


# ---------------- сборка конспекта для печати ----------------
def _notebook_sides(spec, page_ids):
    """Какие страницы тетради лежат на каждой стороне каждого листа, который пойдёт в принтер.
    Возвращает [(название, [страницы лицевой стороны слева направо], [страницы оборота])].
    Номера страниц — с 0; чётные — правые страницы разворота (recto), нечётные — левые."""
    lo, hi = min(page_ids), max(page_ids)
    out = []
    if spec["fmt"] == "bifolio":
        n = max(1, int(math.ceil(int(spec["notebook_sheets"]) / 2)))     # двойных листов в тетради
        per = 4 * n
        for b in range(lo // per, hi // per + 1):
            o = b * per
            for i in range(n):
                outside = [o + per - 2 * i - 1, o + 2 * i]
                inside = [o + 2 * i + 1, o + per - 2 * i - 2]
                if any(lo <= p <= hi for p in outside + inside):
                    name = f"двойной лист {i + 1}" + (f" (тетрадь {b + 1})" if hi >= per else "")
                    out.append((name, outside, inside))
    else:
        for i, leaf in enumerate(range(lo // 2, hi // 2 + 1), 1):
            out.append((f"лист {i}", [2 * leaf], [2 * leaf + 1]))
    return out


def render_print(text, font_dir, spec, out_dir, log=print, **opts):
    """Пишет текст на «виртуальных» страницах тетради и сохраняет PDF только с чернилами."""
    spec = dict(PRINT_DEFAULTS, **spec)
    o = dict(DEFAULTS, **{k: v for k, v in opts.items() if v is not None})
    o.pop("start_sheet", None)
    rng = random.Random(o["seed"])
    font = HandFont(font_dir)
    ink = pick_ink(spec, font.ink_rgb, o.get("ink_rgb"))
    recto, verso = page_sheet(spec, o, "recto"), page_sheet(spec, o, "verso")
    start = max(1, int(spec["start_page"])) - 1 if spec["fmt"] == "bifolio" else 0
    auto = spec["fmt"] == "bifolio" and int(spec["notebook_sheets"]) <= 0   # 0 — тетрадь под размер конспекта
    if spec.get("page_numbers", True):
        per = 4 * max(1, int(math.ceil(int(spec["notebook_sheets"]) / 2))) if spec["fmt"] == "bifolio" and not auto else 0
        o["page_numbers"] = dict(offset=start, per=per)   # новая тетрадь — снова с 1
    log(f"Страница тетради: {spec['page_w']:g}×{spec['page_h']:g} мм, строк на странице "
        f"{len(recto['rows'])}, печать {spec['dpi']} dpi.")

    comp = Composer(font, [recto, verso], o, rng, start=start % 2, packer=_pack)
    tasks.write(comp, text)      # абзацы и задачи «Дано | Розв'язок»
    comp.finish()
    while len(comp.pages) > 1 and len(comp.pages) - 1 not in comp.used_pages:
        comp.pages.pop()
    if not comp.used_pages:
        raise ValueError("Нечего печатать: в тексте нет ни одного символа из почерка.")
    pages = {start + i: p for i, p in enumerate(comp.pages)}
    if auto:
        # столько двойных листов, сколько нужно конспекту: каждая половина листа — страница конспекта
        n_bif = max(1, math.ceil((start + len(comp.pages)) / 4))
        spec = dict(spec, notebook_sheets=2 * n_bif)
        log(f"Под конспект: {n_bif} двойных листов ({4 * n_bif} страниц, исписано {start + len(comp.pages)}). "
            f"Сложите их стопкой в тетрадь и скрепите.")
    blank = {"recto": np.zeros(recto["shape"], np.uint8), "verso": np.zeros(verso["shape"], np.uint8)}

    def page_img(p):
        return _unpack(pages[p]) if p in pages else blank["recto" if p % 2 == 0 else "verso"]

    os.makedirs(out_dir, exist_ok=True)
    prev_dir = os.path.join(out_dir, "превью")
    os.makedirs(prev_dir, exist_ok=True)
    for old in os.listdir(prev_dir):
        if old.lower().endswith(".jpg"):
            os.remove(os.path.join(prev_dir, old))
    previews = []
    for p in sorted(pages):
        kind = "recto" if p % 2 == 0 else "verso"
        path = os.path.join(prev_dir, f"стр_{p + 1:02d}.jpg")
        imwrite_any(path, _preview(_unpack(pages[p]), spec, kind, ink), [cv2.IMWRITE_JPEG_QUALITY, 88])
        previews.append(path)

    sides = _notebook_sides(spec, list(pages))
    cs = ink_colorspace(ink)
    w_mm = float(spec["page_w"]) * (2 if spec["fmt"] == "bifolio" else 1)
    h_mm = float(spec["page_h"])
    files = {k: os.path.join(out_dir, n) for k, n in
             (("both", "двусторонняя_печать.pdf"), ("front", "1_лицевые_стороны.pdf"), ("back", "2_обороты.pdf"))}
    pdfs = {k: PdfWriter(p) for k, p in files.items()}
    try:
        for name, front, back in sides:
            for side, ids in (("front", front), ("back", back)):
                img = _place(np.hstack([page_img(p) for p in ids]), spec, side)
                img, pw, ph = _feed(img, spec, w_mm, h_mm)
                data = zlib.compress(img.tobytes(), 6)
                for k in ("both", side):
                    pdfs[k].add_page(data, img.shape[1], img.shape[0], pw, ph, cs)
    finally:
        for p in pdfs.values():
            p.close()

    nb = spec["fmt"] == "bifolio"
    first, last = min(pages) + 1, max(pages) + 1
    log(f"Конспект: {len(pages)} стр. (страницы тетради {first}–{last}).")
    if nb:
        log("На печать: " + "; ".join(f"{n} — стр. {'/'.join(str(p + 1) for p in fr)} и "
                                      f"{'/'.join(str(p + 1) for p in bk)}" for n, fr, bk in sides))
        if not auto:
            log(f"Следующий конспект в этой тетради начните со страницы № {last + 1}.")
    if font.missing:
        log("Нет в почерке (пропущены): " + " ".join(sorted(font.missing)))
    _write_howto(os.path.join(out_dir, "КАК_ПЕЧАТАТЬ.txt"), spec, sides, *_feed(np.zeros((1, 1)), spec, w_mm, h_mm)[1:])
    log(f"Готово: {len(sides)} {'двойных ' if nb else ''}лист(ов) с двух сторон → {out_dir}\n"
        f"Сначала посмотрите превью, потом читайте КАК_ПЕЧАТАТЬ.txt.")
    return previews


def _write_howto(path, spec, sides, w_mm, h_mm):
    nb = spec["fmt"] == "bifolio"
    n = len(sides)
    what = "двойных листов (разворотов)" if nb else "листов"
    lines = [
        "КАК ПЕЧАТАТЬ КОНСПЕКТ НА ТЕТРАДНЫЕ ЛИСТЫ",
        "",
        f"Нужно: {n} {what} тетради, каждый печатается с двух сторон.",
        f"Размер бумаги: {w_mm:g} × {h_mm:g} мм — в настройках принтера «Свой размер / Custom»,",
        "лоток ручной подачи (обходной лоток). Печать ЦВЕТНАЯ.",
        "Масштаб: 100% / «Фактический размер». НЕ «Вписать в страницу» и НЕ «Подогнать по размеру»!",
    ]
    if nb:
        long_side = max(w_mm, h_mm)
        lines += [
            (f"Двойной лист кладётся в принтер короткой стороной вперёд, сгибом поперёк ({w_mm:g} мм шириной)."
             if spec.get("feed_rotate", True) else "Двойной лист кладётся в принтер длинной стороной вперёд."),
            f"Подойдёт обычный A4-принтер, если в лотке ручной подачи можно задать длину бумаги {long_side:g} мм",
            "(у большинства можно до 356 мм — формат Legal). Если нельзя — A3-принтер в копицентре.",
            "",
            "Подготовка: разогните скрепки и аккуратно достаньте двойные листы, не путая порядок.",
            "Двойной лист 1 — самый внешний (на нём первая и последняя страницы), дальше — внутрь к середине.",
            "Лицевая сторона двойного листа — та, что снаружи, когда тетрадь закрыта.",
        ]
        for name, fr, bk in sides:
            lines.append(f"  {name}: снаружи стр. {fr[0] + 1} | {fr[1] + 1}, внутри стр. {bk[0] + 1} | {bk[1] + 1}")
    else:
        lines += ["", "Лицевая сторона листа — правая страница тетради (красное поле справа)."]
    lines += [
        "",
        "Сначала обязательно пробный лист (кнопка «Пробный лист» в программе), если ещё не печатали",
        "на этом принтере: он покажет, как переворачивать листы и куда сдвигает принтер.",
        "",
        "СПОСОБ 1 — принтер сам печатает с двух сторон:",
        "  файл «двусторонняя_печать.pdf», двусторонняя печать, переворот — как получилось на пробном листе.",
        "",
        "СПОСОБ 2 — вручную (надёжнее для тонкой тетрадной бумаги):",
        f"  1) положите {n} лист(ов) в лоток и напечатайте «1_лицевые_стороны.pdf»;",
        "  2) пронумеруйте листы карандашом в уголке (потом сотрёте), чтобы не перепутать;",
        "  3) переверните стопку так же, как переворачивали пробный лист, и напечатайте «2_обороты.pdf».",
        "     Первым в принтер должен пойти лист 1.",
        "",
        "Струйный принтер выглядит больше похоже на ручку, лазерный слегка блестит на свету.",
        "Хотите поменять цвет — номер образца на вкладке 4, и соберите заново.",
    ]
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines) + "\n")


# ---------------- пробный лист ----------------
def _font(px):
    for name in ("arial.ttf", "Arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, max(8, int(px)))
        except OSError:
            pass
    return ImageFont.load_default(size=max(8, int(px)))


def _ruler(d, P, x_red, y, fnt):
    """Шкала поперёк красной линии: число, на которое попала линия, = поправка вправо, мм."""
    lw = max(2, int(round(P(0.12))))
    d.line([(P(x_red - 10.4), P(y)), (P(x_red + 10.4), P(y))], fill=(0, 0, 0), width=lw)
    for m in range(-10, 11):
        x = P(x_red + m)
        t = 3.0 if m == 0 else 2.0 if m % 2 == 0 else 1.0
        d.line([(x, P(y - t)), (x, P(y + t))], fill=(0, 0, 0), width=lw * 2 if m == 0 else lw)
        if m % 2:
            continue          # нечётные без подписи: читаются между соседними
        label = str(m)
        tw = d.textlength(label, font=fnt)
        ty = P(y - 3.4) - fnt.size if m % 4 == 0 else P(y + 2.6)
        d.text((x - tw / 2, ty), label, fill=(0, 0, 0), font=fnt)


def _vernier(d, P, x0, G, step, fnt):
    """Черточки через (клетка + 0,5 мм): ровно на линию клетки ложится одна из них."""
    lw = max(2, int(round(P(0.12))))
    K = int(math.ceil(step))
    for k in range(-K, K + 1):
        y = P(G + (step + 0.5) * k)
        d.line([(P(x0), y), (P(x0 + 7), y)], fill=(0, 0, 0), width=lw)
        d.text((P(x0 + 8), y - fnt.size * 0.55), str(k), fill=(0, 0, 0), font=fnt)
    d.text((P(x0), P(G - (step + 0.5) * K - 3.2) - fnt.size * 0.5), "клетки", fill=(0, 0, 0), font=fnt)


TEST_TEXT = ("Проба друку: літери стоять на лініях клітинок, а текст не заходить за червоне поле. "
             "Механіка рідин і газів: тиск p = F / S, рівняння нерозривності S1 * v1 = S2 * v2. ") * 12


class _Full(Exception):
    pass


class _OnePage(Composer):
    """Для пробного листа: пишем, пока есть строки, и не заводим вторую страницу."""

    def _new_page(self):
        if self.pages:
            raise _Full
        super()._new_page()


def make_test_sheet(font_dir, spec, out_dir, log=print, **opts):
    """Пробный лист (2 страницы: лицо и оборот) со шкалами, образцами цвета и пробным текстом."""
    spec = dict(PRINT_DEFAULTS, **spec)
    o = dict(DEFAULTS, **{k: v for k, v in opts.items() if v is not None})
    o.pop("start_sheet", None)
    o["indent"] = 0.0
    font = HandFont(font_dir) if os.path.exists(os.path.join(font_dir, "font.json")) else None
    ppm = spec["dpi"] / 25.4
    W, H = float(spec["page_w"]), float(spec["page_h"])
    nb = spec["fmt"] == "bifolio"
    halves = ["verso", "recto"] if nb else None
    step = ruling_step(spec)
    ink = pick_ink(spec, font.ink_rgb if font else (30, 50, 150), o.get("ink_rgb"))
    colors = [(i, INK_CHOICES[i]) for i in INK_CHOICES] + [(0, tuple(o.get("ink_rgb") or
                                                                    (font.ink_rgb if font else (30, 50, 150))))]

    def P(mm):
        return mm * ppm

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "0_пробный_лист.pdf")
    pdf = PdfWriter(path)
    try:
        for side in ("front", "back"):
            kinds = halves or (["recto"] if side == "front" else ["verso"])
            Wt = W * len(kinds)
            im = Image.new("RGB", (int(round(Wt * ppm)), int(round(H * ppm))), "white")
            d = ImageDraw.Draw(im)
            f_big, f_small = _font(P(4.0)), _font(P(2.0))
            color_rows, text_rows = [], []        # (строка, цвет) для почерка
            for hi, kind in enumerate(kinds):
                x0 = hi * W
                title = ({"front": "СНАРУЖИ", "back": "ВНУТРИ"} if nb else
                         {"front": "ЛИЦЕВАЯ СТОРОНА", "back": "ОБОРОТ"})[side] + "   ↑ верх"
                tw = d.textlength(title, font=f_big)
                d.text((P(x0 + W / 2) - tw / 2, P(7)), title, fill=(0, 0, 0), font=f_big)
                red = _red_x(spec, kind)
                if red is not None:
                    for y in (24.0, H - 22.0):
                        _ruler(d, P, x0 + red, y, f_small)
                        d.text((P(x0 + red + (11 if kind == "verso" else -18)), P(y) - f_small.size * 0.5),
                               "поле", fill=(0, 0, 0), font=f_small)
                vern = kind == "recto" or not nb
                G = round(H / 2 / step) * step
                vx = x0 + float(spec["inner"]) + 1 if kind == "recto" else x0 + W - float(spec["inner"]) - 13
                if vern:
                    _vernier(d, P, vx, G, step, f_small)
                # почерк: те же строки, что и в настоящем конспекте
                rows = page_sheet(spec, o, kind)["rows"]
                xo = P(x0)
                with_colors = font is not None and side == "front" and kind == "recto"
                used_top = P(32)
                if with_colors:
                    crow = [r for r in rows if r["base"] >= P(36)][:len(colors)]
                    for r, (num, rgb) in zip(crow, colors):
                        left = xo + P(float(spec["inner"]) + 27)
                        r = dict(r, left=left, right=min(r["right"] + xo, left + P(85)),
                                 clip_l=left - P(2), clip_r=min(r["clip_r"] + xo, left + P(100)))
                        color_rows.append((r, rgb))
                        d.text((left - P(6), r["base"] - f_big.size * 0.85), str(num), fill=(0, 0, 0), font=f_big)
                    if crow:
                        used_top = crow[-1]["bottom"] + P(4)
                if font is None:
                    continue
                for r in rows:
                    if r["top"] < used_top or r["bottom"] > P(H - 30):
                        continue
                    r = {k: (v + xo if k in ("left", "right", "clip_l", "clip_r") else v) for k, v in r.items()}
                    if vern and kind == "recto":
                        r["left"] = max(r["left"], P(vx + 16))
                    elif vern:
                        r["right"] = min(r["right"], P(vx - 4))
                    r["clip_l"], r["clip_r"] = max(r["clip_l"], xo), min(r["clip_r"], xo + P(W))
                    text_rows.append((r, ink))
            rgb = np.array(im)
            del im, d
            hw_rows = color_rows + text_rows
            if hw_rows:
                sheet = {"name": "проба", "img": None, "info": None, "rows": [r for r, _ in hw_rows],
                         "pitch": page_sheet(spec, o, kinds[0])["pitch"], "shape": rgb.shape[:2]}
                comp = _OnePage(font, [sheet], o, random.Random(o["seed"]))
                # образцы цвета — по одному слову в своей строке, дальше сплошной пробный текст
                try:
                    for _ in color_rows:
                        comp.paragraph("Механіка рідин і газів")
                    comp.paragraph(TEST_TEXT)
                except _Full:
                    pass
                cov = comp.pages[0]
                g = 0.025 * sheet["pitch"]
                for r, c in hw_rows:
                    ya, yb = max(0, int(r["top"] - g)), min(rgb.shape[0], int(math.ceil(r["bottom"] + g)))
                    xa, xb = max(0, int(r["clip_l"])), min(rgb.shape[1], int(math.ceil(r["clip_r"])))
                    a = cov[ya:yb, xa:xb, None]
                    inkf = np.array(c, np.float32) / 255.0
                    rgb[ya:yb, xa:xb] = (rgb[ya:yb, xa:xb] * (1 - a * (1 - inkf))).round().astype(np.uint8)
                del comp, cov
            img, pw, ph = _feed(_place(rgb, spec, side), spec, Wt, H)
            pdf.add_page(zlib.compress(img.tobytes(), 6), img.shape[1], img.shape[0], pw, ph, b"/DeviceRGB")
    finally:
        pdf.close()
    log(f"Пробный лист → {path}")
    return path
