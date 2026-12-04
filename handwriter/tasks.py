"""Задачи в оформлении «Дано | СІ | Розв'язок … Відповідь» и подсчёт чисел в фигурных скобках.

Как писать задачу в тексте конспекта:

    Задача 1. Визначити тиск води на дні резервуара глибиною 4 м.
    Дано:
    h = 4 м
    d = 40 см | 0,4 м          <- после «|» — перевод в СІ (на листе: «d = 40 см = 0,4 м»)
    ρ = 1000 кг/м³
    g = 9,81 м/с²
    Знайти: p – ?
    Розв'язок:
    1) p = ρ * g * h = 1000 * 9,81 * 4 = {ρ*g*h} Па.
    Відповідь: p = {p/1000:2} кПа.

В фигурных скобках — выражение, программа сама считает его и пишет результат, поэтому числа
в решении всегда верные. Переменные берутся из «Дано» (значение в СІ, если оно есть) и из уже
посчитанных строк: в «p = … = {…}» результат запоминается как p. {выражение:2} — 2 знака
после запятой; без числа — 4 значащие цифры. Можно: + - * / ^ ( ), sqrt, sin, cos, tan, log,
ln, exp, pi (или π), числа через запятую или точку, степени ² ³.
"""
import ast
import math
import operator
import re
import unicodedata

HEADS = {
    "given": re.compile(r"^\s*(дано)\s*(?::\s*(.*))?$", re.I),
    "find": re.compile(r"^\s*(знайти|найти)\s*(?::\s*(.*))?$", re.I),
    "sol": re.compile(r"^\s*(розв[’'ʼ`]?язок|розв[’'ʼ`]?язання|рішення|решение)\s*(?::\s*(.*))?$", re.I),
    "ans": re.compile(r"^\s*(відповідь|ответ)\s*(?::\s*(.*))?$", re.I),
}
STEP_NUM = re.compile(r"^\s*(\d+\s*[).])\s+")
SUP_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
TO_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


class Task:
    def __init__(self, head):
        self.heads = {"given": head.strip() + ":"}
        self.given = []        # [(текст, текст в СІ или None)]
        self.unknown = []      # ["p – ?"]
        self.steps = []        # строки решения
        self.answer = None     # строка ответа (без слова «Відповідь»)

    @property
    def has_si(self):
        return any(si for _, si in self.given)


# ---------------- счёт ----------------
FUNCS = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan, "tg": math.tan,
         "log": math.log10, "lg": math.log10, "ln": math.log, "exp": math.exp, "abs": abs,
         "asin": math.asin, "acos": math.acos, "atan": math.atan, "rad": math.radians, "deg": math.degrees}
CONSTS = {"pi": math.pi, "π": math.pi, "e": math.e}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _norm_name(s):
    return unicodedata.normalize("NFKC", s.strip())


def _prep_expr(expr):
    """Выражение как пишут в тетради -> Python: 9,81 -> 9.81, ^ и ² -> **, · × -> *, √ -> sqrt."""
    e = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", lambda m: "**(" + m.group(1).translate(SUP_MAP) + ")", expr)
    e = e.replace("^", "**").replace("·", "*").replace("×", "*").replace("−", "-").replace("–", "-")
    e = e.replace("√", "sqrt")
    e = re.sub(r"(\d),(\d)", r"\1.\2", e)
    return unicodedata.normalize("NFKC", e)


def evaluate(expr, names):
    """Безопасно считает выражение (только числа, переменные, + - * / ^ и функции)."""
    tree = ast.parse(_prep_expr(expr), mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Name):
            if n.id in names:
                return names[n.id]
            if n.id in CONSTS:
                return CONSTS[n.id]
            raise ValueError(f"не знаю, что такое «{n.id}» — задайте её в «Дано» или раньше в решении")
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCS and not n.keywords:
            return FUNCS[n.func.id](*[ev(a) for a in n.args])
        if isinstance(n, ast.NamedExpr):
            v = ev(n.value)
            names[n.target.id] = v
            return v
        raise ValueError("так считать не умею")
    return float(ev(tree))


def fmt_num(x, digits=None):
    """Число как в тетради: запятая, без лишних нулей; очень большие/малые — 1,23·10⁻⁶."""
    if digits is not None:
        s = f"{x:.{digits}f}"
    elif x == 0:
        s = "0"
    else:
        e = math.floor(math.log10(abs(x)))
        if -4 <= e < 7:
            d = max(0, 3 - e)                 # 4 значащие цифры
            s = f"{round(x, d):.{d}f}"
            if "." in s:
                s = s.rstrip("0").rstrip(".")
        else:
            m = round(x / 10 ** e, 2)
            if abs(m) >= 10:
                m, e = m / 10, e + 1
            s = f"{m:.2f}".rstrip("0").rstrip(".") + "·10" + str(e).translate(TO_SUP)
    if s in ("-0", "-0.0"):
        s = s[1:]
    return s.replace(".", ",")


NUM = re.compile(r"[-−]?\d+(?:[.,]\d+)?(?:\s*[·*×]\s*10\s*(?:\^\s*\(?\s*([-−]?\d+)\s*\)?|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))?")


def parse_quantity(s):
    """«1,01·10⁻⁶ м²/с» -> 1.01e-6; без числа — None."""
    m = NUM.search(s)
    if not m:
        return None
    mant = float(re.sub(r"\s*[·*×].*$", "", m.group(0)).replace(",", ".").replace("−", "-"))
    exp = m.group(1) or (m.group(2).translate(SUP_MAP) if m.group(2) else None)
    return mant * 10 ** int(exp.replace("−", "-")) if exp else mant


# Где кончается одна запись «x = … = {…}» и начинается следующая.
SEP = re.compile(r":(?!=)|;|,\s|\s—\s|\b(?:тому|звідки|тоді|де|отже|оскільки|откуда|тогда|где|значит)\b", re.I)
ASSIGN = re.compile(r"([^\W\d][\w₀₁₂₃₄₅₆₇₈₉]*)\s*=(?!=)")
BRACE = re.compile(r"\{([^{}]+)\}")


def fill_numbers(line, names):
    """Заменяет {выражение} результатом. В записи «x = … = {…}» последний результат
    запоминается как x — его можно использовать дальше."""
    parts, out, pos = [], [], 0
    for m in BRACE.finditer(line):
        parts.append(line[pos:m.start()])
        parts.append(m)
        pos = m.end()
    parts.append(line[pos:])
    if len(parts) == 1:
        return line
    # текст с метками вместо скобок — по нему ищем, к какой переменной относится результат
    marked = "".join(p if isinstance(p, str) else f"\x00{i}\x00" for i, p in enumerate(parts))
    results = {}
    seg_start = 0
    bounds = [m.start() for m in SEP.finditer(marked)] + [len(marked)]
    for b in bounds:
        seg = marked[seg_start:b]
        ids = [int(x) for x in re.findall(r"\x00(\d+)\x00", seg)]
        for i in ids:
            expr = parts[i].group(1)
            digits = None
            mm = re.match(r"^(.*?)(?::\s*(\d+))\s*$", expr, re.S)
            if mm and not expr.rstrip().endswith(":="):
                expr, digits = mm.group(1), int(mm.group(2))
            try:
                v = evaluate(expr, names)
            except Exception as e:      # noqa: BLE001 — показываем человеку, что не так
                raise ValueError(f"Не получилось посчитать {{{parts[i].group(1)}}} в строке «{line.strip()}»: {e}")
            results[i] = (v, digits)
        if ids:
            a = ASSIGN.search(re.sub(r"\x00\d+\x00", "#", seg))
            if a:
                names[_norm_name(a.group(1))] = results[ids[-1]][0]
        seg_start = b
    for i, p in enumerate(parts):
        out.append(p if isinstance(p, str) else fmt_num(*results[i]))
    return "".join(out)


def _given_var(text, si, names):
    """«h = 40 см | 0,4 м» -> names['h'] = 0.4."""
    if "=" not in text:
        return
    name, val = text.split("=", 1)
    name = _norm_name(name)
    if not name.isidentifier():
        return
    v = parse_quantity(si) if si else None
    if v is None:
        v = parse_quantity(val)
    if v is not None:
        names[name] = v


def _unknown(s):
    s = s.strip().rstrip(",;")
    if not s:
        return None
    return s if "?" in s else s + " – ?"


SUB_DIG = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_LAT_GR = "A-Za-zΑ-Ωα-ω"


def pretty(s):
    """Как это пишут ручкой: ρ * g * h -> ρ·g·h, F1 / S1 -> F₁/S₁, d1 -> d₁ (индекс внизу)."""
    if not s:
        return s
    s = re.sub(r"\s*[*·×]\s*", "·", s)
    s = re.sub(r"(?<=\S) +/ +(?=\S)", "/", s)
    s = re.sub(r"(?<=\s)-(?=\s)|(?<![\w)])-(?=\d)", "−", s)        # минус, а не дефис
    s = re.sub(rf"(?<![{_LAT_GR}\d])([{_LAT_GR}]{{1,2}})(\d{{1,2}})(?![\d]|[,.]\d)",
               lambda m: m.group(1) + m.group(2).translate(SUB_DIG), s)
    return s


def prose_math(s):
    """Формулы в обычном тексте конспекта пишутся так же, как в задачах: «F / S» и «(v1 + v2)/2»
    становятся дробью столбиком, «*» — точкой, v1 — v₁."""
    if not s:
        return s
    # « - » между словами — это тире, а не минус
    s = re.sub(r"(?<=[а-яёіїєґА-ЯЁІЇЄҐ,]) - (?=\S)", " — ", s)
    if not s or "/" not in s and "*" not in s and not re.search(r"[A-Za-zΑ-ω]\d", s):
        return s
    s = re.sub(r"(?<=\S) +/ +(?=\S)", "/", s)
    # скобки рядом с «/» — одним словом, чтобы вся скобка стала числителем или знаменателем
    s = re.sub(r"\([^()]*\)(?=/)|(?<=/)\([^()]*\)", lambda m: re.sub(r"\s+", "", m.group(0)), s)
    return pretty(s)


def parse(text):
    """Текст конспекта -> список: ("par", строка) или ("task", Task). Числа в {} уже посчитаны."""
    items, task, state = [], None, None
    names = {}

    def close():
        nonlocal task, state
        if task is not None:
            items.append(("task", task))
        task, state = None, None

    for raw in text.split("\n"):
        line = raw.rstrip()
        if state is None:
            m = HEADS["given"].match(line)
            if m:
                task, state, names = Task(m.group(1)), "given", {}
                rest = (m.group(2) or "").strip()
                if rest:
                    line = rest
                else:
                    continue
            else:
                items.append(("par", fill_numbers(line, names)))
                continue
        if state in ("given", "find"):
            m_find, m_sol = HEADS["find"].match(line), HEADS["sol"].match(line)
            if m_find:
                state = "find"
                for u in re.split(r"[;,]\s+", (m_find.group(2) or "").strip()):
                    if _unknown(u):
                        task.unknown.append(_unknown(u))
                continue
            if m_sol:
                state = "sol"
                task.heads["sol"] = m_sol.group(1) + ":"
                rest = (m_sol.group(2) or "").strip()
                if rest:
                    task.steps.append(fill_numbers(rest, names))
                continue
            if not line.strip():
                continue
            if state == "find" or line.strip().endswith("?"):
                task.unknown.append(_unknown(fill_numbers(line, names)))
                continue
            left, si = (line.split("|", 1) + [None])[:2]
            left, si = fill_numbers(left.strip(), names), (fill_numbers(si.strip(), names) if si else None)
            task.given.append((left, si or None))
            _given_var(left, si, names)
            continue
        if state == "sol":
            m = HEADS["ans"].match(line)
            if m:
                task.heads["ans"] = m.group(1) + ":"
                rest = (m.group(2) or "").strip()
                if rest:
                    task.answer = fill_numbers(rest, names)
                    close()
                else:
                    state = "ans"
                continue
            if not line.strip():
                if task.steps:
                    close()
                    items.append(("par", ""))
                continue
            task.steps.append(fill_numbers(line.strip(), names))
            continue
        if state == "ans":
            if line.strip():
                task.answer = fill_numbers(line.strip(), names)
                close()
            continue
    close()
    for _, t in (i for i in items if i[0] == "task"):
        # всё посчитано — теперь записываем «по-тетрадному»
        t.given = [(pretty(g), pretty(s)) for g, s in t.given]
        t.unknown = [pretty(u) for u in t.unknown]
        t.steps = [pretty(s) for s in t.steps]
        t.answer = pretty(t.answer)
        t.heads.setdefault("sol", "Розв'язок:")
        ua = any(ch in "іїєґ'’" for h in t.heads.values() for ch in h.lower())
        t.heads["si"] = "СІ:" if ua else "СИ:"
        t.heads.setdefault("ans", "Відповідь:" if ua else "Ответ:")
    return items


def write(comp, text):
    """Пишет текст конспекта: обычные абзацы и задачи в оформлении «Дано | Розв'язок»."""
    text = text.replace("\r", "").replace("\t", " ").replace("…", "...")
    for kind, x in parse(text):
        if kind == "task":
            comp.task(x)
        else:
            x = prose_math(x)
            # «Задача 3. Умова…» в тетради пишут как «№3» — отдельной строкой или прямо перед умовою
            m = re.match(r"^\s*(?:Задача|Задание|Завдання)\s*№?\s*(\d+)\s*[.:)]?\s+(.*)$", x, re.S)
            if m and comp.rng.random() < 0.5:
                comp.paragraph("№" + m.group(1), indent=False)
                comp.paragraph(m.group(2))
            elif m:
                comp.paragraph(f"№{m.group(1)}. {m.group(2)}")
            else:
                comp.paragraph(x)
