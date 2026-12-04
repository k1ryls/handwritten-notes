"""Окно программы «Рукописный конспект»."""
import os
import queue
import threading
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, ttk

from handwriter.extract import extract_font
from handwriter.printing import (INK_CHOICES, apply_readings, load_settings, make_test_sheet, render_print,
                                 save_settings)
from handwriter.render import list_sheets, parse_weights, read_text, render_text
from handwriter.template import CHARSETS, DEFAULT_SETS, append_template, generate_template

HERE = os.path.dirname(os.path.abspath(__file__))
SHEETS_DIR = os.path.join(HERE, "листы")     # сохранённые фото чистых страниц, берутся по очереди
PRINT_CFG = os.path.join(HERE, "печать.json")  # размеры тетради и поправки принтера (запоминаются)
TASK_TEMPLATE = """
Задача 1. Визначити тиск води на дні резервуара, якщо глибина води 40 см.
Дано:
h = 40 см | 0,4 м
ρ = 1000 кг/м³
g = 9,81 м/с²
Знайти: p – ?
Розв'язок:
1) За основним рівнянням гідростатики: p = ρ * g * h = 1000 * 9,81 * 0,4 = {ρ*g*h} Па.
Відповідь: p ≈ {p/1000:2} кПа.
"""
SET_NAMES = {"ru_lower": "русские строчные", "ru_upper": "русские заглавные", "digits": "цифры",
             "punct": "знаки препинания", "en_lower": "латинские строчные", "en_upper": "латинские заглавные",
             "ua": "украинские буквы (і ї є ґ)",
             "physics": "для физики: ρ λ ν μ η Δ α β γ ω φ τ σ π ε θ Σ Ω √ ≈ ° ± · × ² ³ ₁ ₂ → [ ]"}


def open_path(p):
    try:
        os.startfile(p)
    except Exception:
        pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Рукописный конспект")
        self.geometry("860x800")
        self.q = queue.Queue()
        self.font_dir = tk.StringVar(value=os.path.join(HERE, "my_font"))

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Папка почерка:").pack(side="left")
        ttk.Entry(top, textvariable=self.font_dir).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Button(top, text="…", width=3, command=self.pick_font_dir).pack(side="left")

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8)
        nb.add(self.tab_template(nb), text="1. Шаблон")
        nb.add(self.tab_extract(nb), text="2. Мой почерк")
        nb.add(self.tab_render(nb), text="3. Конспект")
        nb.add(self.tab_print(nb), text="4. Печать на тетрадь")
        self.nb = nb

        self.log_box = tk.Text(self, height=8, state="disabled", bg="#f4f4f4")
        self.log_box.pack(fill="x", padx=8, pady=8)
        self.after(100, self.pump)

    # ---------- общее ----------
    def pick_font_dir(self):
        d = filedialog.askdirectory(initialdir=self.font_dir.get())
        if d:
            self.font_dir.set(d)

    def log(self, msg):
        self.q.put(msg)

    def pump(self):
        while not self.q.empty():
            item = self.q.get()
            if callable(item):
                item()
                continue
            self.log_box.configure(state="normal")
            self.log_box.insert("end", item + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        self.after(100, self.pump)

    def run_bg(self, fn, done=None):
        def work():
            try:
                res = fn()
                if done:
                    self.q.put(lambda: done(res))
            except Exception as e:
                self.log(f"Ошибка: {e}")
        threading.Thread(target=work, daemon=True).start()

    # ---------- 1. шаблон ----------
    def tab_template(self, nb):
        f = ttk.Frame(nb, padding=12)
        ttk.Label(f, text="Распечатайте шаблон, впишите каждый символ своей ручкой и сфотографируйте листы.\n"
                          "Чем больше вариантов каждой буквы, тем живее получится текст.\n"
                          "Совет: 3-й вариант каждой буквы обведите ещё раз (как «наведённую» букву) —\n"
                          "в конспекте он будет попадаться реже других (настройка «Частота вариантов букв», вкладка 3).",
                  justify="left").pack(anchor="w")
        self.sets = {}
        box = ttk.LabelFrame(f, text="Какие символы", padding=8)
        box.pack(fill="x", pady=8)
        for k in CHARSETS:
            v = tk.BooleanVar(value=k in DEFAULT_SETS)
            self.sets[k] = v
            ttk.Checkbutton(box, text=SET_NAMES[k], variable=v).pack(anchor="w")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="Вариантов каждого символа:").pack(side="left")
        self.variants = tk.IntVar(value=3)
        ttk.Spinbox(row, from_=1, to=5, textvariable=self.variants, width=4).pack(side="left", padx=5)
        row2 = ttk.Frame(f)
        row2.pack(fill="x", pady=4)
        ttk.Label(row2, text="Свои доп. символы (например  ∑√≈°±):").pack(side="left")
        self.extra = tk.StringVar()
        ttk.Entry(row2, textvariable=self.extra, width=25).pack(side="left", padx=5)
        ttk.Button(f, text="Создать шаблон для печати", command=self.make_template).pack(anchor="w", pady=(10, 4))
        ttk.Button(f, text="Дописать недостающие символы (доп. лист к уже заполненному шаблону)",
                   command=self.add_template).pack(anchor="w")
        ttk.Label(f, text="«Дописать» добавляет только новые символы (например, украинские буквы):\n"
                          "старые листы и их фото остаются годными, заново ничего заполнять не нужно.",
                  foreground="#666", justify="left").pack(anchor="w", pady=6)
        return f

    def _chosen_sets(self):
        sets = [k for k, v in self.sets.items() if v.get()]
        if not sets and not self.extra.get().strip():
            messagebox.showwarning("Шаблон", "Выберите хотя бы один набор символов.")
            return None
        return sets

    def make_template(self):
        sets = self._chosen_sets()
        if sets is None:
            return
        fd = self.font_dir.get()
        if os.path.exists(os.path.join(fd, "font.json")) and not messagebox.askyesno(
                "Шаблон", "В этой папке уже есть почерк. Будет напечатан полный новый комплект листов "
                          "(с новыми номерами). Уже заполненные листы и буквы никуда не денутся.\n\n"
                          "Если нужно только добавить несколько символов, нажмите «Нет» и выберите "
                          "«Дописать недостающие символы».\n\nСоздать полный комплект заново?"):
            return

        def job():
            pdf, n = generate_template(fd, sets, self.variants.get(), self.extra.get())
            self.log(f"Шаблон: {n} лист(ов) → {pdf}")
            return pdf
        self.run_bg(job, open_path)

    def add_template(self):
        sets = self._chosen_sets()
        if sets is None:
            return
        fd = self.font_dir.get()
        if not os.path.exists(os.path.join(fd, "layout.json")):
            messagebox.showinfo("Шаблон", "Шаблона ещё нет — сначала нажмите «Создать шаблон для печати».")
            return

        def job():
            pdf, n = append_template(fd, sets, self.variants.get(), self.extra.get())
            self.log(f"Доп. шаблон: {n} лист(ов) → {pdf}" if pdf else "Все выбранные символы уже есть в шаблоне.")
            return pdf
        self.run_bg(job, lambda p: p and open_path(p))

    # ---------- 2. почерк ----------
    def tab_extract(self, nb):
        f = ttk.Frame(nb, padding=12)
        ttk.Label(f, text="Выберите фото или сканы заполненных листов (можно все сразу, в любом порядке).\n"
                          "Советы: лист целиком в кадре, все 4 чёрных квадрата видны, ровный свет без теней,\n"
                          "лист лежит ровно, снимать сверху. Скан — идеально. Переснятый лист можно загрузить ещё раз.\n"
                          "Важно: в Telegram отправляйте «как файл» — обычное фото там сильно сжимается,\n"
                          "и буквы получаются размытыми.",
                  justify="left").pack(anchor="w")
        ttk.Button(f, text="Загрузить фото листов…", command=self.extract).pack(anchor="w", pady=10)
        ttk.Button(f, text="Открыть проверку (зелёные рамки — символ найден)",
                   command=lambda: open_path(os.path.join(self.font_dir.get(), "debug"))).pack(anchor="w")
        ttk.Button(f, text="Открыть папку с буквами",
                   command=lambda: open_path(os.path.join(self.font_dir.get(), "glyphs"))).pack(anchor="w", pady=4)
        ttk.Label(f, text="Плохую букву можно удалить из папки glyphs — тогда она возьмётся из другого варианта.",
                  foreground="#666").pack(anchor="w", pady=6)
        return f

    def extract(self):
        fd = self.font_dir.get()
        if not os.path.exists(os.path.join(fd, "layout.json")):
            messagebox.showwarning("Почерк", "Сначала создайте шаблон на вкладке 1 (в этой же папке почерка).")
            return
        files = filedialog.askopenfilenames(filetypes=[("Фото и PDF", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp *.pdf"),
                                                    ("PDF", "*.pdf"), ("Все файлы", "*.*")])
        if files:
            self.log("Обработка фото…")
            self.run_bg(lambda: extract_font(list(files), fd, log=self.log))

    # ---------- 3. конспект ----------
    def tab_render(self, nb):
        f = ttk.Frame(nb, padding=12)
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        ttk.Label(bar, text="Текст конспекта (пустая строка = отступ между абзацами):").pack(side="left")
        ttk.Button(bar, text="Открыть .txt…", command=self.load_txt).pack(side="right")
        ttk.Button(bar, text="Вставить задачу (Дано / Розв'язок)",
                   command=self.insert_task).pack(side="right", padx=6)
        self.text = tk.Text(f, height=10, wrap="word")
        self.text.pack(fill="both", expand=True, pady=4)

        # листы: папка с фото чистых страниц (по очереди) или одно фото
        self.paper = tk.StringVar(value=SHEETS_DIR)
        r = ttk.Frame(f)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Чистые листы:", width=20).pack(side="left")
        ttk.Entry(r, textvariable=self.paper).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Button(r, text="Папка…", command=self.pick_paper_dir).pack(side="left")
        ttk.Button(r, text="Одно фото…", command=self.pick_paper).pack(side="left", padx=(4, 0))
        r = ttk.Frame(f)
        r.pack(fill="x", pady=2)
        self.sheets_info = ttk.Label(r, foreground="#555")
        self.sheets_info.pack(side="left", padx=(0, 8))
        ttk.Button(r, text="Открыть папку листов", command=self.open_sheets).pack(side="right")
        self.start_sheet = tk.IntVar(value=1)
        ttk.Spinbox(r, from_=1, to=99, textvariable=self.start_sheet, width=4).pack(side="right", padx=(4, 10))
        ttk.Label(r, text="Начать с листа №").pack(side="right")
        self.paper.trace_add("write", lambda *_: self.update_sheets_info())
        self.update_sheets_info()

        self.out_dir = tk.StringVar(value=os.path.join(HERE, "result"))
        r = ttk.Frame(f)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Куда сохранить:", width=20).pack(side="left")
        ttk.Entry(r, textvariable=self.out_dir).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Button(r, text="…", width=3, command=self.pick_out).pack(side="left")

        g = ttk.LabelFrame(f, text="Настройки", padding=6)
        g.pack(fill="x", pady=6)
        self.opt = {}
        spec = [("size", "Размер букв (доля строки)", 0.36, 0.2, 0.6, 0.02),
                ("jitter", "Небрежность", 1.0, 0.0, 2.5, 0.1),
                ("letter_spacing", "Между буквами", -0.03, -0.2, 0.5, 0.01),
                ("word_spacing", "Между словами", 1.1, 0.3, 2.5, 0.05),
                ("indent", "Красная строка", 2.0, 0.0, 6.0, 0.5),
                ("descender", "Хвосты ниже линии (доля)", 0.32, 0.0, 0.45, 0.02),
                ("cells_per_line", "Клеток на строку (лист в клетку)", 2, 1, 3, 1),
                ("pitch_px", "Шаг строк вручную, px (0 = авто)", 0, 0, 400, 1),
                ("mistakes", "Зачёркивания (на 100 слов, 0 = нет)", 1.0, 0.0, 5.0, 0.5),
                ("drift", "Неровность почерка (0 = ровно)", 1.0, 0.0, 2.5, 0.1)]
        for i, (key, label, val, lo, hi, step) in enumerate(spec):
            var = tk.DoubleVar(value=val)
            self.opt[key] = var
            ttk.Label(g, text=label).grid(row=i // 2, column=(i % 2) * 2, sticky="w", padx=4, pady=2)
            ttk.Spinbox(g, from_=lo, to=hi, increment=step, textvariable=var, width=7).grid(
                row=i // 2, column=(i % 2) * 2 + 1, sticky="w", padx=4)
        self.ink = None
        self.pencil_lines = tk.BooleanVar(value=True)
        ttk.Checkbutton(g, text="Линии в задачах — карандашом (иначе ручкой)", variable=self.pencil_lines).grid(
            row=len(spec) // 2 + 1, column=0, columnspan=4, sticky="w", padx=4, pady=(4, 0))
        ttk.Label(g, text="Частота вариантов букв 1, 2, 3…").grid(
            row=len(spec) // 2 + 2, column=0, sticky="w", padx=4, pady=(4, 0))
        self.variant_weights = tk.StringVar(value="5 5 1 5 5")
        ttk.Entry(g, textvariable=self.variant_weights, width=16).grid(
            row=len(spec) // 2 + 2, column=1, sticky="w", padx=4, pady=(4, 0))
        ttk.Label(g, text="«5 5 1 5 5» — 3-й (обведённый) вариант в 5 раз реже; 0 — не брать; пусто — поровну",
                  foreground="#666").grid(row=len(spec) // 2 + 2, column=2, columnspan=2, sticky="w", padx=4,
                                          pady=(4, 0))
        r = ttk.Frame(f)
        r.pack(fill="x")
        self.ink_btn = ttk.Button(r, text="Цвет чернил: как на скане", command=self.pick_ink)
        self.ink_btn.pack(side="left")
        ttk.Button(r, text="Собрать конспект", command=self.render).pack(side="right")
        ttk.Button(r, text="Открыть результат (все страницы)",
                   command=lambda: open_path(self.out_dir.get())).pack(side="right", padx=6)
        r = ttk.Frame(f)
        r.pack(fill="x", pady=(6, 0))
        ttk.Button(r, text="Собрать для печати на настоящую тетрадь (вкладка 4)",
                   command=self.render_print).pack(side="right")
        return f

    def insert_task(self):
        """Заготовка задачи в месте курсора: оформление «Дано | Розв'язок» и подсчёт в {…}."""
        self.text.insert("insert", TASK_TEMPLATE)
        self.text.see("insert")
        self.log("Вставлена заготовка задачи. После «|» — перевод в СІ; в {фигурных скобках} программа "
                 "сама посчитает число (переменные — из «Дано» и из прошлых строк решения). "
                 "Пример — файл задачі_механіка_рідин.txt («Открыть .txt…»).")

    def load_txt(self):
        p = filedialog.askopenfilename(initialdir=HERE, filetypes=[("Текст", "*.txt"), ("Все файлы", "*.*")])
        if p:
            try:
                self.text.delete("1.0", "end")
                self.text.insert("1.0", read_text(p))
            except Exception as e:
                messagebox.showerror("Текст", str(e))

    def pick_paper(self):
        p = filedialog.askopenfilename(filetypes=[("Фото и PDF", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp *.pdf"),
                                                    ("PDF", "*.pdf"), ("Все файлы", "*.*")])
        if p:
            self.paper.set(p)

    def pick_paper_dir(self):
        d = filedialog.askdirectory(initialdir=self.paper.get() if os.path.isdir(self.paper.get()) else SHEETS_DIR)
        if d:
            self.paper.set(d)

    def open_sheets(self):
        p = self.paper.get()
        open_path(p if os.path.isdir(p) else os.path.dirname(p) or SHEETS_DIR)

    def update_sheets_info(self):
        p = self.paper.get()
        files = list_sheets(p) if os.path.exists(p) else []
        if not files:
            txt = "Нет фото листов — положите фото чистых страниц в папку или выберите фото."
        elif len(files) == 1:
            txt = f"Все страницы на листе «{os.path.basename(files[0])}»."
        else:
            names = " → ".join(os.path.basename(x) for x in files)
            txt = f"Страницы по очереди: {names} → снова первый"
        self.sheets_info.configure(text=txt)

    def pick_out(self):
        d = filedialog.askdirectory(initialdir=self.out_dir.get())
        if d:
            self.out_dir.set(d)

    def pick_ink(self):
        c = colorchooser.askcolor(title="Цвет чернил")
        if c and c[0]:
            self.ink = [int(x) for x in c[0]]
            self.ink_btn.configure(text=f"Цвет чернил: {c[1]}")

    def _render_opts(self):
        """Настройки почерка с вкладки 3 (общие для картинки и для печати) или None."""
        try:
            o = {k: float(v.get()) for k, v in self.opt.items()}
        except (tk.TclError, ValueError):
            messagebox.showwarning("Конспект", "В настройках должны быть числа (дробная часть через точку).")
            return None
        o["cells_per_line"] = int(o["cells_per_line"])
        try:
            o["variant_weights"] = parse_weights(self.variant_weights.get())
        except ValueError:
            messagebox.showwarning("Конспект", "«Частота вариантов букв» — числа через пробел, например 5 5 1 5 5.")
            return None
        o["task_lines"] = "pencil" if self.pencil_lines.get() else "pen"
        o["ink_rgb"] = self.ink
        return o

    def _text_and_font(self):
        text = self.text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Конспект", "Вставьте текст конспекта (вкладка 3).")
            return None
        if not os.path.exists(os.path.join(self.font_dir.get(), "font.json")):
            messagebox.showwarning("Конспект", "Почерк ещё не загружен (вкладка 2).")
            return None
        return text

    def render(self):
        text = self._text_and_font()
        fd, paper, out = self.font_dir.get(), self.paper.get(), self.out_dir.get()
        if text is None:
            return
        if not os.path.exists(paper) or not list_sheets(paper):
            messagebox.showwarning("Конспект", "Нет фото чистого листа: положите фото страниц в папку листов "
                                               "или выберите одно фото.")
            return
        o = self._render_opts()
        if o is None:
            return
        try:
            o["start_sheet"] = max(1, int(self.start_sheet.get()))
        except (tk.TclError, ValueError):
            messagebox.showwarning("Конспект", "«Начать с листа №» — должно быть число.")
            return
        self.log("Собираю конспект…")

        def done(paths):
            # одна страница — сразу её; несколько — папку, где видны все страницы и общий PDF
            if paths:
                open_path(paths[0] if len(paths) == 1 else os.path.dirname(paths[0]))
        self.run_bg(lambda: render_text(text, fd, paper, out, log=self.log, **o), done)

    # ---------- 4. печать на настоящую тетрадь ----------
    def tab_print(self, nb):
        f = ttk.Frame(nb, padding=10)
        ttk.Label(f, text="Принтер печатает ТОЛЬКО почерк синим цветом — прямо на настоящие листы тетради.\n"
                          "Клетки и красное поле уже есть на бумаге, поэтому лист выглядит как написанный ручкой.\n"
                          "Текст и размер букв берутся с вкладки 3.", justify="left").pack(anchor="w")
        self.ps = load_settings(PRINT_CFG)
        self.pv = {}

        box = ttk.LabelFrame(f, text="1. Тетрадь (измерьте линейкой один раз — всё запоминается)", padding=6)
        box.pack(fill="x", pady=(8, 4))
        r = ttk.Frame(box)
        r.pack(fill="x")
        v = self.pv["fmt"] = tk.StringVar(value=self.ps["fmt"])
        ttk.Radiobutton(r, text="Отдельные листы", value="leaf", variable=v).pack(side="left")
        ttk.Radiobutton(r, text="Двойные листы (разогнуть скрепки, напечатать, собрать тетрадь обратно)",
                        value="bifolio", variable=v).pack(side="left", padx=12)
        r = ttk.Frame(box)
        r.pack(fill="x", pady=2)
        v = self.pv["ruling"] = tk.StringVar(value=self.ps["ruling"])
        ttk.Radiobutton(r, text="в клетку", value="grid", variable=v).pack(side="left")
        ttk.Radiobutton(r, text="в линейку", value="lined", variable=v).pack(side="left", padx=12)
        g = ttk.Frame(box)
        g.pack(fill="x")
        spec = [("page_w", "Ширина страницы, мм", 60, 300, 0.5),
                ("page_h", "Высота страницы, мм", 60, 400, 0.5),
                ("margin", "От края до красной линии, мм", 0, 80, 0.5),
                ("cell", "Клетка, мм", 3, 10, 0.1),
                ("inner", "Отступ от корешка, мм", 3, 40, 1),
                ("line_step", "Шаг линейки, мм", 4, 15, 0.1),
                ("top", "Отступ сверху, мм", 5, 60, 1),
                ("bottom", "Отступ снизу, мм", 5, 60, 1),
                ("notebook_sheets", "Листов в тетради (0 = под размер конспекта)", 0, 200, 2),
                ("start_page", "Начать со страницы № (для двойных)", 1, 400, 1)]
        for i, (key, label, lo, hi, step) in enumerate(spec):
            v = self.pv[key] = tk.DoubleVar(value=self.ps[key])
            ttk.Label(g, text=label).grid(row=i // 2, column=(i % 2) * 2, sticky="w", padx=4, pady=1)
            ttk.Spinbox(g, from_=lo, to=hi, increment=step, textvariable=v, width=7).grid(
                row=i // 2, column=(i % 2) * 2 + 1, sticky="w", padx=(4, 24))
        v = self.pv["page_numbers"] = tk.BooleanVar(value=bool(self.ps.get("page_numbers", True)))
        ttk.Checkbutton(box, text="Номера страниц внизу во внешнем углу (вашим почерком; у двойных — 1…"
                                  "число страниц тетради)", variable=v).pack(anchor="w", pady=(4, 0))
        ttk.Label(box, text="Ширина — одной страницы (у двойного листа — половина). Поле: от внешнего края страницы "
                            "до красной линии,\n0 — если красной линии нет. Листов в тетради: 0 — программа сама берёт столько двойных листов,\n"
                            "сколько нужно конспекту (обе половины каждого листа исписаны); число с обложки (12, 24…) —\n"
                            "конспект — часть целой тетради (к концу тетради идут пустые страницы).", foreground="#666", justify="left").pack(anchor="w", pady=(4, 0))

        box = ttk.LabelFrame(f, text="2. Пробный лист (один раз на принтер и пачку тетрадей)", padding=6)
        box.pack(fill="x", pady=4)
        r = ttk.Frame(box)
        r.pack(fill="x")
        ttk.Button(r, text="Сделать пробный лист (PDF)", command=self.make_test).pack(side="left")
        ttk.Label(r, text="Распечатайте его с двух сторон на тетрадном листе — так же, как потом конспект.",
                  foreground="#666").pack(side="left", padx=8)
        g = ttk.Frame(box)
        g.pack(fill="x", pady=4)
        ttk.Label(g, text="Шкала «поле»: на каком\nчисле красная линия?").grid(row=0, column=1, padx=6)
        ttk.Label(g, text="Шкала «клетки»: какая черточка\nлегла точно на линию клетки?").grid(row=0, column=2, padx=6)
        self.read = {}
        for i, (side, name) in enumerate((("front", "Лицевая (снаружи):"), ("back", "Оборот (внутри):")), 1):
            ttk.Label(g, text=name).grid(row=i, column=0, sticky="w")
            for j, kind in enumerate(("ruler", "vern"), 1):
                v = self.read[(side, kind)] = tk.StringVar()
                ttk.Entry(g, textvariable=v, width=8).grid(row=i, column=j, pady=1)
        ttk.Button(g, text="Учесть показания", command=self.apply_readings).grid(row=1, column=3, padx=10)
        ttk.Button(g, text="Сбросить поправки", command=self.reset_shifts).grid(row=2, column=3, padx=10)
        ttk.Label(box, text="Если на двух шкалах «поле» числа разные — впишите среднее. Пустое поле — без изменений.",
                  foreground="#666").pack(anchor="w")
        self.shift_info = ttk.Label(box, foreground="#225")
        self.shift_info.pack(anchor="w", pady=2)
        self.update_shift_info()
        v = self.pv["back_rot180"] = tk.BooleanVar(value=bool(self.ps["back_rot180"]))
        ttk.Checkbutton(box, text="Оборот вышел вверх ногами («↑ верх» смотрит вниз) — переворачивать его",
                        variable=v).pack(anchor="w")
        r = ttk.Frame(box)
        r.pack(fill="x", pady=(4, 0))
        ttk.Label(r, text="Цвет ручки: образец №").pack(side="left")
        v = self.pv["ink_choice"] = tk.IntVar(value=int(self.ps["ink_choice"]))
        ttk.Spinbox(r, from_=0, to=max(INK_CHOICES), textvariable=v, width=4).pack(side="left", padx=5)
        ttk.Label(r, text="(с пробного листа; 0 — цвет со скана или выбранный на вкладке 3)",
                  foreground="#666").pack(side="left")

        r = ttk.Frame(f)
        r.pack(fill="x", pady=8)
        ttk.Button(r, text="3. Собрать для печати", command=self.render_print).pack(side="left")
        ttk.Button(r, text="Открыть папку печати", command=lambda: open_path(self.print_dir())).pack(side="left", padx=6)
        return f

    def print_dir(self):
        d = os.path.join(self.out_dir.get(), "печать")
        os.makedirs(d, exist_ok=True)
        return d

    def _print_spec(self):
        """Настройки тетради из окна (и сохраняет их) или None."""
        s = dict(self.ps)
        try:
            for k, v in self.pv.items():
                s[k] = v.get()
            for k in ("notebook_sheets", "start_page", "ink_choice"):
                s[k] = int(float(s[k]))
        except (tk.TclError, ValueError):
            messagebox.showwarning("Печать", "В размерах тетради должны быть числа (дробная часть через точку).")
            return None
        s["back_rot180"] = bool(s["back_rot180"])
        s["page_numbers"] = bool(s.get("page_numbers", True))
        self.ps = s
        save_settings(PRINT_CFG, s)
        return s

    def update_shift_info(self):
        s = self.ps
        self.shift_info.configure(
            text=f"Поправки сейчас: лицевая — вправо {s['front_dx']:+.1f} мм, вниз {s['front_dy']:+.1f} мм;  "
                 f"оборот — вправо {s['back_dx']:+.1f} мм, вниз {s['back_dy']:+.1f} мм")

    def apply_readings(self):
        s = self._print_spec()
        if s is None:
            return
        vals = {}
        try:
            for key, v in self.read.items():
                t = v.get().strip().replace(",", ".").replace("−", "-")
                vals[key] = float(t) if t else None
        except ValueError:
            messagebox.showwarning("Печать", "Показания шкал — числа, например 3 или -2.")
            return
        if all(x is None for x in vals.values()):
            messagebox.showinfo("Печать", "Впишите числа с пробного листа.")
            return
        for side in ("front", "back"):
            apply_readings(s, side, vals[(side, "ruler")], vals[(side, "vern")])
        save_settings(PRINT_CFG, s)
        for v in self.read.values():
            v.set("")
        self.update_shift_info()
        self.log("Поправки учтены. Можно напечатать пробный лист ещё раз: теперь на шкале «поле» красная линия "
                 "должна попасть на 0, а на линию клетки — черточка 0.")

    def reset_shifts(self):
        if not messagebox.askyesno("Печать", "Обнулить поправки принтера?"):
            return
        s = self._print_spec()
        if s is None:
            return
        for k in ("front_dx", "front_dy", "back_dx", "back_dy"):
            s[k] = 0.0
        save_settings(PRINT_CFG, s)
        self.update_shift_info()

    def make_test(self):
        s, o = self._print_spec(), self._render_opts()
        if s is None or o is None:
            return
        fd, out = self.font_dir.get(), self.print_dir()
        self.log("Делаю пробный лист…")
        self.run_bg(lambda: make_test_sheet(fd, s, out, log=self.log, **o), open_path)

    def render_print(self):
        text = self._text_and_font()
        if text is None:
            return
        s, o = self._print_spec(), self._render_opts()
        if s is None or o is None:
            return
        fd, out = self.font_dir.get(), self.print_dir()
        self.log("Собираю конспект для печати на тетрадь…")
        self.run_bg(lambda: render_print(text, fd, s, out, log=self.log, **o),
                    lambda paths: open_path(out))


if __name__ == "__main__":
    App().mainloop()
