"""Рукописный конспект без окон — для скриптов и для Claude (скил .claude/skills/handwritten-notes).

    .venv\\Scripts\\python.exe konspekt.py check  текст.txt          проверить текст: абзацы, задачи, ошибки, нет в почерке
    .venv\\Scripts\\python.exe konspekt.py photo  текст.txt          конспект на фото листов (папка листы) -> result
    .venv\\Scripts\\python.exe konspekt.py print  текст.txt          PDF для печати на настоящую тетрадь -> result/печать
    .venv\\Scripts\\python.exe konspekt.py test-sheet                 пробный лист для калибровки принтера
    .venv\\Scripts\\python.exe konspekt.py font                       какие символы есть в почерке
    .venv\\Scripts\\python.exe konspekt.py extract фото1.jpg скан.pdf  загрузить заполненный шаблон почерка

Текст можно передать и через stdin: «-» вместо имени файла. Настройки тетради берутся из печать.json
(их можно переопределить флагами). Код выхода 0 — всё хорошо, 1 — ошибка (сообщение в stderr).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from handwriter import printing, tasks  # noqa: E402
from handwriter.extract import extract_font  # noqa: E402
from handwriter.render import HandFont, parse_weights, read_text, render_text  # noqa: E402

FONT = os.path.join(HERE, "my_font")
SHEETS = os.path.join(HERE, "листы")
CFG = os.path.join(HERE, "печать.json")
OUT = os.path.join(HERE, "result")


def _text(path):
    if path == "-":
        data = sys.stdin.buffer.read()
        for enc in ("utf-8-sig", "cp1251"):
            try:
                return data.decode(enc)
            except UnicodeDecodeError:
                pass
        raise ValueError("текст из stdin не в UTF-8 и не в Windows-1251")
    return read_text(path)


def _opts(a):
    o = dict(seed=a.seed, mistakes=a.mistakes, drift=a.drift, jitter=a.jitter, size=a.size)
    if a.variant_weights is not None:
        o["variant_weights"] = parse_weights(a.variant_weights)
    if getattr(a, "pen_lines", False):
        o["task_lines"] = "pen"
    return {k: v for k, v in o.items() if v is not None}


def _spec(a):
    s = printing.load_settings(CFG)
    for key, val in (("fmt", a.fmt), ("page_w", a.page_w), ("page_h", a.page_h), ("margin", a.margin),
                     ("notebook_sheets", a.notebook_sheets), ("start_page", a.start_page)):
        if val is not None:
            s[key] = val
    if a.no_page_numbers:
        s["page_numbers"] = False
    return s


def cmd_check(a):
    text = _text(a.text).replace("\r", "").replace("\t", " ").replace("…", "...")
    items = tasks.parse(text)            # ошибки в {формулах} вылетят здесь с номером строки
    font = HandFont(a.font)
    pars = [x for k, x in items if k == "par" and x.strip()]
    tsk = [x for k, x in items if k == "task"]
    print(f"Абзацев: {len(pars)}, задач: {len(tsk)}, символов: {len(text)}")
    for i, t in enumerate(tsk, 1):
        print(f"  задача {i}: дано {len(t.given)}, найти {len(t.unknown)}, шагов {len(t.steps)}, "
              f"ответ: {t.answer or '— НЕТ'}")
    shown = [x.replace("_", "") for x in pars]   # что попадёт на лист: без «{…}», «|», «_подчёркиваний_»
    for t in tsk:
        shown += list(t.heads.values()) + [g for g, _ in t.given] + [s or "" for _, s in t.given]
        shown += t.unknown + t.steps + [t.answer or ""]
    missing = sorted({c for s in shown for c in s if not c.isspace() and not font.variants(c)})
    print("Нет в почерке (будут пропущены): " + (" ".join(missing) if missing else "—"))
    words = len(text.split())
    print(f"Примерно страниц тетради: {max(1, round(words / 95))} (≈95 слов на страницу, задачи занимают больше)")


def cmd_photo(a):
    render_text(_text(a.text), a.font, a.sheets, a.out, start_sheet=a.start_sheet, **_opts(a))


def cmd_print(a):
    printing.render_print(_text(a.text), a.font, _spec(a), a.out, **_opts(a))


def cmd_test_sheet(a):
    printing.make_test_sheet(a.font, _spec(a), a.out, **_opts(a))


def cmd_font(a):
    font = HandFont(a.font)
    chars = sorted(font.by_char)
    counts = {}
    for c in chars:
        counts.setdefault(len(font.by_char[c]), []).append(c)
    print(f"Символов в почерке: {len(chars)}, x-высота {font.xheight:.0f} px шаблона")
    for n in sorted(counts):
        print(f"  {n} вариант(а): {''.join(counts[n])}")


def cmd_extract(a):
    extract_font(a.photos, a.font)


def main(argv=None):
    p = argparse.ArgumentParser(prog="konspekt", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--font", default=FONT, help="папка почерка (по умолчанию my_font)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def hand(sp):
        sp.add_argument("--seed", type=int, help="число для повторяемого результата")
        sp.add_argument("--mistakes", type=float, help="зачёркиваний на 100 слов (по умолчанию 1, 0 — нет)")
        sp.add_argument("--drift", type=float, help="неровность почерка (по умолчанию 1, 0 — ровно)")
        sp.add_argument("--jitter", type=float, help="небрежность (по умолчанию 1)")
        sp.add_argument("--size", type=float, help="размер букв, доля строки (по умолчанию 0.36)")
        sp.add_argument("--variant-weights", help="частота вариантов букв, например «5 5 1 5 5»")
        sp.add_argument("--pen-lines", action="store_true", help="линии в задачах ручкой, а не карандашом")

    def notebook(sp):
        sp.add_argument("--fmt", choices=["leaf", "bifolio"], help="отдельные листы или двойные листы")
        sp.add_argument("--page-w", type=float, help="ширина страницы, мм")
        sp.add_argument("--page-h", type=float, help="высота страницы, мм")
        sp.add_argument("--margin", type=float, help="от края до красной линии, мм")
        sp.add_argument("--notebook-sheets", type=int, help="листов в тетради (0 — под размер конспекта)")
        sp.add_argument("--start-page", type=int, help="с какой страницы тетради начать")
        sp.add_argument("--no-page-numbers", action="store_true", help="без номеров страниц внизу")

    sp = sub.add_parser("check", help="проверить текст")
    sp.add_argument("text")
    sp.set_defaults(fn=cmd_check)

    sp = sub.add_parser("photo", help="конспект на фото листов")
    sp.add_argument("text")
    sp.add_argument("--sheets", default=SHEETS, help="фото листа, папка с листами или PDF")
    sp.add_argument("--start-sheet", type=int, default=1)
    sp.add_argument("--out", default=OUT)
    hand(sp)
    sp.set_defaults(fn=cmd_photo)

    sp = sub.add_parser("print", help="PDF для печати на тетрадь")
    sp.add_argument("text")
    sp.add_argument("--out", default=os.path.join(OUT, "печать"))
    hand(sp)
    notebook(sp)
    sp.set_defaults(fn=cmd_print)

    sp = sub.add_parser("test-sheet", help="пробный лист")
    sp.add_argument("--out", default=os.path.join(OUT, "печать"))
    hand(sp)
    notebook(sp)
    sp.set_defaults(fn=cmd_test_sheet)

    sp = sub.add_parser("font", help="символы в почерке")
    sp.set_defaults(fn=cmd_font)

    sp = sub.add_parser("extract", help="загрузить фото/сканы заполненного шаблона")
    sp.add_argument("photos", nargs="+")
    sp.set_defaults(fn=cmd_extract)

    a = p.parse_args(argv)
    try:
        a.fn(a)
    except (ValueError, OSError) as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
