"""
Интерактивный драйвер Buckshot Roulette (Double or Nothing) — TUI-версия.

Запуск:  python3 play.py

Драйвер НЕ содержит игровой логики: на твоём ходу он показывает ВСЕ легальные
действия, отранжированные движком (1 = лучшее), с оценкой каждого. Выбор — за
тобой: стрелки ↑/↓ + Enter, либо номер варианта + Enter. Движок лишь советует;
если считаешь, что он ошибается — играй свой вариант, состояние обновится
честно по твоим наблюдениям (real_shot / real_use / real_reload).

Интерфейс: экран перерисовывается целиком, вся актуальная информация всегда
на одном экране + лента последних событий. Подробный лог каждого действия и
полные дампы состояния пишутся в файл buckshot_ГГГГММДД_ЧЧММСС.log.

Игра ведётся от начала до конца: игра N, раунды 1..3. Победа в 3-м раунде ->
новая игра (предметы переносятся, движку выставляется carry). HP в начале
раунда не спрашиваются — оба стартуют с максимума.

Коды предметов (регистр не важен):
  g лупа       c сигареты    b пиво       s пила
  h наручники  i инвертор    a адреналин  p телефон
  m просрочка

Быстрые ответы:
  l / b = live / blank (боевой / холостой)     y / n = да / нет
Ход дилера: sm (выстрелил в тебя) | ss (в себя) | u <код> (использовал предмет)
Коррекция HP (пропустил событие): hp на ходу дилера, f в меню своего хода.
Телефон вводится как говорит игра: `5 b` = «5-й патрон холостой» (текущий = №1).
Пустой ввод = вариант по умолчанию (в [скобках]).
"""
from __future__ import annotations

import datetime
import os
import sys

from dataclasses import dataclass, field

from buckshot_don import (
    Item, Act, Action, GameState, PLAYER, DEALER,
    st, ranked_moves, is_denial_use, real_shot, real_use, real_reload,
    _hand_value, _joint_pool, _known_truth,
)

DEPTH = 18   # жирные раунды с большими руками требуют 18+; после ~14 дерево
             # обычно исчерпывается и глубже почти ничего не стоит
ROUNDS_PER_GAME = 3

CODE = {
    "g": Item.MAGNIFYING_GLASS, "c": Item.CIGARETTES, "b": Item.BEER,
    "s": Item.HANDSAW, "h": Item.HANDCUFFS, "i": Item.INVERTER,
    "a": Item.ADRENALINE, "p": Item.BURNER_PHONE, "m": Item.EXPIRED_MEDICINE,
}
NAME = {v: k for k, v in CODE.items()}
RUS = {
    Item.MAGNIFYING_GLASS: "лупа", Item.CIGARETTES: "сигареты", Item.BEER: "пиво",
    Item.HANDSAW: "пила", Item.HANDCUFFS: "наручники", Item.INVERTER: "инвертор",
    Item.ADRENALINE: "адреналин", Item.BURNER_PHONE: "телефон",
    Item.EXPIRED_MEDICINE: "просрочка",
}

# ------------------------- ANSI -------------------------

def _ansi_ok() -> bool:
    if os.name == "nt":
        os.system("")            # включает VT-обработку в новых Windows-консолях
    return sys.stdout.isatty()

ANSI = _ansi_ok()

def c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if ANSI else s

BOLD = lambda s: c("1", s)
DIM = lambda s: c("2", s)
RED = lambda s: c("31", s)
GRN = lambda s: c("32", s)
YEL = lambda s: c("33", s)
CYN = lambda s: c("36", s)

def clear_screen() -> None:
    if ANSI:
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()
    else:
        print("\n" * 3)


# ------------------------- лог -------------------------

class Log:
    def __init__(self) -> None:
        self.path = datetime.datetime.now().strftime("buckshot_%Y%m%d_%H%M%S.log")
        self._f = open(self.path, "w", encoding="utf-8")

    def write(self, *lines: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        for ln in lines:
            for sub in str(ln).splitlines():
                self._f.write(f"[{ts}] {sub}\n")
        self._f.flush()


def dump_state(s: GameState) -> str:
    """Полный дамп состояния для дебага."""
    out = [f"труба {s.live}L/{s.blank}B (total {s.total()})  turn={'PLAYER' if s.turn == PLAYER else 'DEALER'}"
           f"  saw={s.saw_active} parity={s.invert_parity} actual={s.current_actual} carry={s.carry}"]
    for who, tag in ((PLAYER, "PLAYER"), (DEALER, "DEALER")):
        a = s.actors[who]
        items = " ".join(NAME[i] for i in a.items) or "-"
        out.append(f"  {tag}: hp={a.hp}/{s.max_hp} items=[{items}] cuffed={a.cuffed}"
                   f" just_uncuffed={a.just_uncuffed} known_current={a.known_current}"
                   f" phone={a.phone} pending={a.pending_phone}")
    out.append(f"  p_live(PLAYER)={s.p_live(PLAYER):.3f}  p_live(DEALER)={s.p_live(DEALER):.3f}")
    return "\n".join(out)


# ------------------------- сессия -------------------------

@dataclass
class Session:
    log: Log
    game: int = 1
    round: int = 1
    state: GameState | None = None
    steps: list = field(default_factory=list)   # выполненные шаги ТЕКУЩЕГО хода
    last: str = ""                              # итог предыдущего хода (одна строка)

    def event(self, text: str) -> None:
        """История игры — только в лог-файл, на экран не попадает."""
        self.log.write(f"EVENT: {text}")

    def step_done(self, text: str) -> None:
        self.steps.append(text)
        self.event(text)

    def turn_over(self, text: str) -> None:
        self.steps.clear()
        self.last = text
        self.event(text)


# ------------------------- отрисовка -------------------------

def _hp_bar(hp: int, mx: int) -> str:
    hp = max(0, hp)
    return GRN("█" * hp) + DIM("░" * max(0, mx - hp))

def _intel_line(s: GameState) -> str:
    """Что игрок достоверно знает о патронах (лупа/телефон/дедукция)."""
    parts = []
    ec = s.effective_current(PLAYER)
    if ec is not None:
        parts.append("текущий=" + (RED("LIVE") if ec else CYN("BLANK")))
    for off in sorted(s.actors[PLAYER].phone):
        v = s.actors[PLAYER].phone[off]
        parts.append(f"#{off + 1}=" + (RED("LIVE") if v else CYN("BLANK")))
    return "  ".join(parts)

def render(sess: Session, footer: str = "", pending: str = "") -> None:
    s = sess.state
    p, d = s.actors[PLAYER], s.actors[DEALER]
    w = 62
    clear_screen()
    title = f" BUCKSHOT ROULETTE · игра {sess.game} · раунд {sess.round}/{ROUNDS_PER_GAME} "
    print(BOLD("┌" + title.center(w, "─") + "┐"))

    pl = s.p_live(PLAYER)
    shells = f"труба: {RED(str(s.live) + 'L')}/{CYN(str(s.blank) + 'B')} ({s.total()})"
    print(f"  {shells}   p(боевой)={BOLD(f'{pl:.2f}')}")

    intel = _intel_line(s)
    if intel:
        print(f"  разведка: {intel}")

    flags = []
    if s.saw_active:
        flags.append(YEL("пила активна"))
    if s.invert_parity % 2:
        flags.append(YEL("инвертор висит на текущем"))
    if d.cuffed:
        flags.append(GRN("дилер в наручниках"))
    if p.cuffed:
        flags.append(RED("ты в наручниках"))
    if d.pending_phone:
        flags.append(RED(f"дилер знает {len(d.pending_phone)} патрон(а) с телефона"))
    if flags:
        print("  " + "  ".join(flags))

    pit = " ".join(NAME[i] for i in p.items) or "—"
    dit = " ".join(NAME[i] for i in d.items) or "—"
    print()
    print(f"  ТЫ     {_hp_bar(p.hp, s.max_hp)} {p.hp}/{s.max_hp}   предметы: {BOLD(pit)}")
    print(f"  ДИЛЕР  {_hp_bar(d.hp, s.max_hp)} {d.hp}/{s.max_hp}   предметы: {BOLD(dit)}")
    print()
    if sess.last:
        print(DIM(f"  прошлый ход: {sess.last}"))

    print(DIM("├" + "─" * w + "┤"))
    who = GRN(BOLD("  ТВОЙ ХОД")) if s.turn == PLAYER else RED(BOLD("  ХОД ДИЛЕРА"))
    print(who)
    for i, done in enumerate(sess.steps, 1):
        print(GRN("  ✓ ") + DIM(f"{i}. ") + done)
    if pending:
        n = len(sess.steps) + 1
        print(YEL(BOLD("  ➤ ")) + DIM(f"{n}. ") + pending)
    print(DIM("└" + "─" * w + "┘"))
    if footer:
        print(footer)


# ------------------------- примитивы ввода -------------------------

def ask(sess: Session, prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    while True:
        try:
            raw = input(f"  {prompt}{suffix}: ").strip()
        except EOFError:
            print()
            sys.exit(0)
        if raw == "" and default is not None:
            sess.log.write(f"INPUT: {prompt!r} -> (default) {default!r}")
            return default
        if raw != "":
            sess.log.write(f"INPUT: {prompt!r} -> {raw!r}")
            return raw

def ask_int(sess: Session, prompt: str, default: int | None = None) -> int:
    d = None if default is None else str(default)
    while True:
        v = ask(sess, prompt, d)
        try:
            return int(v)
        except ValueError:
            print("  нужно число")

def ask_bool(sess: Session, prompt: str, default: bool | None = None) -> bool:
    d = None if default is None else ("y" if default else "n")
    while True:
        v = ask(sess, prompt + " (y/n)", d).lower()
        if v in ("y", "yes", "д", "1"):
            return True
        if v in ("n", "no", "н", "0"):
            return False

def ask_live(sess: Session, prompt: str) -> bool:
    while True:
        v = ask(sess, prompt + " (l=боевой / b=холостой)").lower()
        if v in ("l", "live", "б"):
            return True
        if v in ("b", "blank", "х"):
            return False


def _current_possible(s: GameState, was_live: bool) -> bool:
    """Может ли текущий патрон оказаться was_live с точки зрения модели:
    записанные знания (лупа/телефон/дедукция) и счётчики, с учётом parity
    инвертора. False = либо опечатка, либо модель разошлась с реальностью."""
    t = _known_truth(s)
    if t is not None:
        return t == was_live
    pl, pb = _joint_pool(s)
    orig = was_live ^ (s.invert_parity % 2 == 1)     # тип ДО флипа инвертором
    return (pl > 0) if orig else (pb > 0)


def _resync_current(sess: Session, s: GameState, was_live: bool) -> None:
    """Реальность противоречит модели: чистим знания о текущем патроне
    (какой-то прежний ввод был неверен) и, если счётчики не допускают исход,
    правим их минимальным свопом. Мутирует s на месте."""
    s.current_actual = None
    for a in s.actors:
        a.known_current = None
    orig = was_live ^ (s.invert_parity % 2 == 1)
    pl, pb = _joint_pool(s)
    if orig and pl == 0:
        s.live += 1
        if s.blank > 0:
            s.blank -= 1
    elif not orig and pb == 0:
        s.blank += 1
        if s.live > 0:
            s.live -= 1
    sess.log.write(f"SYNC: contradiction on current shell (was_live={was_live}); "
                   f"knowledge cleared, counters -> {s.live}L/{s.blank}B",
                   dump_state(s))


def ask_live_checked(sess: Session, prompt: str, s: GameState) -> bool:
    """ask_live + защита от рассинхрона: невозможный по модели исход не
    принимается молча. Либо переспрашиваем (опечатка), либо осознанно
    ресинхронизируем модель с реальностью."""
    while True:
        v = ask_live(sess, prompt)
        if _current_possible(s, v):
            return v
        t = _known_truth(s)
        know = "неизвестен" if t is None else ("боевой" if t else "холостой")
        print(RED("  ⚠ по модели это невозможно")
              + DIM(f"  (труба {s.live}L/{s.blank}B, текущий по модели: {know},"
                    f" parity={s.invert_parity % 2})"))
        if ask_bool(sess, "это реальность? (y = принять и ресинхронизировать, "
                          "n = опечатка, переспросить)", False):
            _resync_current(sess, s, v)
            return v

def ask_items(sess: Session, prompt: str) -> list[Item]:
    v = ask(sess, prompt + " (коды через пробел, пусто = нет)", "")
    out: list[Item] = []
    for tok in v.split():
        tok = tok.lower()
        if tok in CODE:
            out.append(CODE[tok])
        else:
            print(f"  игнорирую неизвестный код: {tok}")
    return out

def ask_phone(sess: Session, s: GameState) -> tuple[int, bool]:
    """Ввод в нумерации игры: `5 b` = «5-й патрон холостой» (текущий = №1)."""
    hi = s.total()
    while True:
        toks = ask(sess, "телефон: номер патрона и результат (напр. '5 b')").lower().split()
        n: int | None = None
        v: bool | None = None
        for t in toks:
            if t.isdigit():
                n = int(t)
            elif t in ("l", "live", "б"):
                v = True
            elif t in ("b", "blank", "х"):
                v = False
        if n is None:
            print("  нужен номер патрона (текущий = №1)")
            continue
        if not (2 <= n <= hi):
            print(f"  номер должен быть в диапазоне 2..{hi} (текущий = №1, его телефон не называет)")
            continue
        if v is None:
            v = ask_live(sess, f"патрон #{n}")
        return n, v

def ask_observation(sess: Session, it: Item, actor: int, s: GameState):
    """Наблюдение для предмета `it` от актора `actor`.
    Приватные reveal'ы дилера (лупа/телефон) не наблюдаемы -> None."""
    who = "" if actor == PLAYER else " дилера"
    if it is Item.MAGNIFYING_GLASS:
        return ask_live_checked(sess, "лупа показала", s) if actor == PLAYER else None
    if it is Item.BURNER_PHONE:
        return ask_phone(sess, s) if actor == PLAYER else None
    if it is Item.BEER:
        return ask_live_checked(sess, f"пиво{who} выбросило патрон", s)
    if it is Item.EXPIRED_MEDICINE:
        return ask_bool(sess, f"таблетки{who} сработали (+2 HP)? иначе -1")
    return None


# ------------------------- клавиши и меню -------------------------

def _read_key() -> str:
    """Одно нажатие: 'up'/'down'/'enter'/'backspace' или сам символ."""
    if os.name == "nt":
        import msvcrt
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):                       # спец-клавиша
            return {"H": "up", "P": "down"}.get(msvcrt.getwch(), "")
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch in ("\r", "\n"):
            return "enter"
        if ch in ("\x08", "\x7f"):
            return "backspace"
        return ch
    import termios, tty, select
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        # ВАЖНО: os.read, а не sys.stdin.read — иначе Python забуферит хвост
        # escape-последовательности и select() его не увидит.
        ch = os.read(fd, 1).decode(errors="ignore")
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch == "\x1b":                                 # возможно, стрелка
            if select.select([fd], [], [], 0.05)[0]:
                seq = os.read(fd, 1).decode(errors="ignore")
                if seq == "[" and select.select([fd], [], [], 0.05)[0]:
                    return {"A": "up", "B": "down"}.get(
                        os.read(fd, 1).decode(errors="ignore"), "")
            return ""
        if ch in ("\r", "\n"):
            return "enter"
        if ch in ("\x08", "\x7f"):
            return "backspace"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _menu_footer(labels: list[str], sel: int, buf: str) -> str:
    lines = []
    for i, lab in enumerate(labels):
        if i == sel:
            lines.append(YEL(BOLD(f"  ➤ {lab}")))
        else:
            lines.append(f"    {lab}")
    hint = "  выбор: ↑/↓ + Enter  или  номер + Enter   (f = коррекция HP)"
    if buf:
        hint += f"   набрано: {BOLD(buf)}"
    lines.append(DIM(hint))
    return "\n".join(lines)


def choose_ranked(sess: Session, ranked: list) -> "Action | None":
    """Меню всех легальных ходов (1 = лучший по движку). Стрелки/номер + Enter.
    Возвращает выбранный Action; None = запрошена коррекция HP (клавиша f)."""
    best_v = ranked[0][1]
    labels = []
    for i, (a, v) in enumerate(ranked):
        delta = "" if i == 0 else DIM(f"  ({v - best_v:+.1f} к лучшему)")
        tag = GRN(" ← движок") if i == 0 else ""
        denial = YEL(" [denial: сжечь, чтоб не украл]") if is_denial_use(sess.state, a) else ""
        labels.append(f"{i + 1}. {_imperative(a)}{denial}   {DIM(f'оценка {v:+.1f}')}{delta}{tag}")

    if not sys.stdin.isatty():                           # пайп/тест: только номер
        render(sess, footer=_menu_footer(labels, 0, ""))
        while True:
            v = ask(sess, f"твой ход (1..{len(ranked)}, f = коррекция HP)", "1")
            if v.lower() == "f":
                return None
            try:
                n = int(v)
            except ValueError:
                n = 0
            if 1 <= n <= len(ranked):
                return ranked[n - 1][0]
            print(f"  нужен номер в диапазоне 1..{len(ranked)} или f")

    sel, buf = 0, ""
    while True:
        render(sess, footer=_menu_footer(labels, sel, buf))
        k = _read_key()
        if k == "up":
            sel, buf = (sel - 1) % len(ranked), ""
        elif k == "down":
            sel, buf = (sel + 1) % len(ranked), ""
        elif k == "backspace":
            buf = buf[:-1]
        elif k == "f":
            return None                                  # сигнал: коррекция HP
        elif k and k.isdigit():
            buf += k
            if 1 <= int(buf) <= len(ranked):
                sel = int(buf) - 1
            elif len(buf) >= len(str(len(ranked))):      # мусор — сброс
                buf = ""
        elif k == "enter":
            if buf and 1 <= int(buf) <= len(ranked):
                sel = int(buf) - 1
            return ranked[sel][0]


# ------------------------- ходы -------------------------

def _lb(v: bool) -> str:
    return RED("боевой") if v else CYN("холостой")

def someone_dead(s: GameState) -> bool:
    return s.actors[PLAYER].hp <= 0 or s.actors[DEALER].hp <= 0

def fix_hp_prompt(sess: Session) -> None:
    """Ручная коррекция HP — когда пропустил событие (таблетки дилера и т.п.)
    и модель разошлась с реальностью. Честнее, чем фиктивный выстрел."""
    s = sess.state
    who = ask(sess, "чей HP правим (p=твой / d=дилера, пусто = отмена)", "").lower()
    if who not in ("p", "d", "я", "д"):
        return
    idx = PLAYER if who in ("p", "я") else DEALER
    cur = s.actors[idx].hp
    val = ask_int(sess, f"новое значение HP (сейчас {cur}, макс {s.max_hp})")
    s.actors[idx].hp = val
    tag = "твой" if idx == PLAYER else "дилера"
    sess.step_done(f"коррекция: HP {tag} {cur} → {val}")
    sess.log.write(f"FIX HP: {'PLAYER' if idx == PLAYER else 'DEALER'} {cur} -> {val}",
                   dump_state(s))

def _imperative(a) -> str:
    """Рекомендация как инструкция: что физически сделать в игре."""
    if a.kind is Act.SHOOT_SELF:
        return "ВЫСТРЕЛИ В СЕБЯ"
    if a.kind is Act.SHOOT_OPP:
        return "ВЫСТРЕЛИ В ДИЛЕРА"
    if a.item is Item.ADRENALINE:
        return f"АДРЕНАЛИН: укради «{RUS[a.steal]}» у дилера и примени"
    return f"ИСПОЛЬЗУЙ {RUS[a.item].upper()}"

def player_turn(sess: Session) -> None:
    """Твой ход: движок ранжирует ВСЕ легальные действия (1 = лучшее), ты сам
    выбираешь любое — стрелками или номером. Выполненные шаги хода остаются
    на экране с ✓."""
    sess.steps = []
    while True:
        render(sess, pending=DIM(f"считаю варианты (глубина {DEPTH})…"))
        s = sess.state
        ranked = ranked_moves(s, depth=DEPTH)
        sess.log.write("RANKED: " + " | ".join(
            f"{i + 1}. {a} ({v:+.2f})" for i, (a, v) in enumerate(ranked)))
        a = choose_ranked(sess, ranked)
        if a is None:                                    # f: коррекция HP
            fix_hp_prompt(sess)
            if someone_dead(sess.state):
                return
            continue
        rank = next(i for i, (x, _) in enumerate(ranked) if x == a) + 1
        v = ranked[rank - 1][1]
        sess.log.write(f"CHOICE: rank {rank}/{len(ranked)} {a} (eval {v:+.2f})"
                       + ("" if rank == 1 else "  [отклонение от рекомендации]"))
        render(sess, pending=f"{BOLD(YEL(_imperative(a)))}   "
               + DIM(f"(твой выбор: №{rank} из {len(ranked)}, оценка {v:+.1f})"))

        if a.kind is not Act.USE:
            target = "СЕБЯ" if a.kind is Act.SHOOT_SELF else "ДИЛЕРА"
            was_live = ask_live_checked(sess, f"выстрел в {target} оказался", s)
            sess.state = real_shot(s, at_self=(a.kind is Act.SHOOT_SELF), was_live=was_live)
            sess.log.write("STATE after shot:", dump_state(sess.state))
            if not was_live and a.kind is Act.SHOOT_SELF:
                # холостой в себя: ход ПРОДОЛЖАЕТСЯ — шаг остаётся в чек-листе
                sess.step_done(f"выстрелил в себя — {_lb(was_live)} (ход остаётся)")
                if sess.state.total() == 0 or someone_dead(sess.state):
                    return
                continue
            sess.turn_over(f"ты выстрелил в {target.lower()} — {_lb(was_live)}")
            return

        applied = a.steal if a.item is Item.ADRENALINE else a.item
        obs = ask_observation(sess, applied, PLAYER, s)
        sess.state = real_use(s, PLAYER, a.item, observed=obs, steal=a.steal)
        label = f"адреналин → {RUS[a.steal]}" if a.item is Item.ADRENALINE else RUS[a.item]
        sess.step_done(f"использовал: {label}" + _obs_suffix(applied, obs))
        sess.log.write(f"USE by PLAYER: {a} obs={obs}", dump_state(sess.state))
        if sess.state.total() == 0 or someone_dead(sess.state):
            return

def _obs_suffix(it: Item, obs) -> str:
    if obs is None:
        return ""
    if it is Item.MAGNIFYING_GLASS:
        return f" — {_lb(obs)}"
    if it is Item.BEER:
        return f" — выпал {_lb(obs)}"
    if it is Item.BURNER_PHONE:
        n, v = obs
        return f" — патрон #{n} {_lb(v)}"
    if it is Item.EXPIRED_MEDICINE:
        return " — сработали (+2)" if obs else " — не сработали (−1)"
    return ""

def dealer_turn(sess: Session) -> None:
    """Ход дилера: ты вводишь его действия по одному, они копятся на экране с ✓."""
    sess.steps = []
    hint = ("что сделал дилер?  " + BOLD("sm") + "=выстрелил в тебя  "
            + BOLD("ss") + "=в себя  " + BOLD("u <код>") + "=предмет  "
            + BOLD("hp") + "=коррекция HP")
    while True:
        render(sess, pending=hint)
        s = sess.state
        cmd = ask(sess, "дилер").lower().split()
        if not cmd:
            continue
        head = cmd[0]

        if head in ("ss", "self", "shoot-self"):
            was_live = ask_live_checked(sess, "выстрел в СЕБЯ оказался", s)
            sess.state = real_shot(s, at_self=True, was_live=was_live)
            sess.log.write("STATE after dealer self-shot:", dump_state(sess.state))
            if not was_live:
                sess.step_done(f"дилер выстрелил в себя — {_lb(was_live)} (ход остаётся у него)")
                if sess.state.total() == 0 or someone_dead(sess.state):
                    return
                continue
            sess.turn_over(f"дилер выстрелил в себя — {_lb(was_live)}")
            return

        if head in ("sm", "so", "me", "shoot-me", "shoot-opp"):
            was_live = ask_live_checked(sess, "выстрел В ТЕБЯ оказался", s)
            sess.state = real_shot(s, at_self=False, was_live=was_live)
            sess.turn_over(f"дилер выстрелил В ТЕБЯ — {_lb(was_live)}")
            sess.log.write("STATE after dealer shot at player:", dump_state(sess.state))
            return

        if head in ("u", "use"):
            if len(cmd) < 2 or cmd[1] not in CODE:
                print("  укажи код предмета: u p / u s / …")
                continue
            it = CODE[cmd[1]]
            if it not in s.actors[DEALER].items:
                print(f"  (в модели у дилера нет «{RUS[it]}» — синхронизирую с реальностью)")
                sess.log.write(f"SYNC: dealer used {it} not present in model hand")
            steal = None
            if it is Item.ADRENALINE:
                codes = " ".join(NAME[i] for i in s.actors[PLAYER].items) or "—"
                print(f"  что дилер украл у тебя? доступно: {codes}")
                tok = ask(sess, "украдено (код)").lower()
                if tok not in CODE:
                    print("  неизвестный код — пропускаю")
                    continue
                steal = CODE[tok]
            applied = steal if steal is not None else it
            obs = ask_observation(sess, applied, DEALER, s)
            sess.state = real_use(s, DEALER, it, observed=obs, steal=steal)
            label = f"адреналин → {RUS[steal]}" if steal is not None else RUS[it]
            sess.step_done(f"дилер использовал: {label}" + _obs_suffix(applied, obs))
            sess.log.write(f"USE by DEALER: {it} steal={steal} obs={obs}", dump_state(sess.state))
            if sess.state.total() == 0 or someone_dead(sess.state):
                return
            continue

        if head in ("hp", "fix"):
            fix_hp_prompt(sess)
            if someone_dead(sess.state):
                return
            continue

        print("  не понял. примеры: sm / ss / u p / hp")


# ------------------------- раунды и перезарядки -------------------------

def setup_round(sess: Session, first_ever: bool) -> None:
    """Начало раунда: HP обоих = максимум, полный ввод трубы и предметов.
    carry выставляется автоматически на победном (3-м) раунде игры."""
    header = (f"\n  ── ИГРА {sess.game} · РАУНД {sess.round}/{ROUNDS_PER_GAME} · новый раунд ──\n"
              + DIM("  HP обоих = максимум раунда, предметы перечисли все с нуля\n"))
    clear_screen()
    print(BOLD(f"  BUCKSHOT ROULETTE · лог: {sess.log.path}"))
    print(header)

    default_max = sess.state.max_hp if sess.state is not None else 4
    mx = ask_int(sess, "максимум HP в раунде", default_max)
    live = ask_int(sess, "боевых в трубе", 2)
    blank = ask_int(sess, "холостых", 2)
    pit = ask_items(sess, "ВСЕ твои предметы")
    dit = ask_items(sess, "ВСЕ предметы дилера")

    carry = sess.round == ROUNDS_PER_GAME
    if first_ever:
        sess.state = st(live, blank, mx, mx, mx, pitems=pit, ditems=dit, carry=carry)
        sess.state.turn = PLAYER
    else:
        s = real_reload(sess.state, live, blank, pit, dit, player_first=True)
        s.max_hp = mx
        s.actors[PLAYER].hp = mx
        s.actors[DEALER].hp = mx
        s.carry = carry
        sess.state = s
    sess.steps = []
    sess.last = ""
    sess.event(f"раунд {sess.round}/{ROUNDS_PER_GAME} игры {sess.game}: "
               f"{live}L/{blank}B, HP {mx}/{mx}" + ("  [carry]" if carry else ""))
    sess.log.write(f"ROUND START game={sess.game} round={sess.round} carry={carry}",
                   dump_state(sess.state))

CARRY_WARN = 60.0    # |Δ| ≥ двух сильных предметов — сообщаем явно

def carry_report(sess: Session, s: GameState) -> None:
    """Что обе стороны уносят в следующую игру (по шкале _ITEM_CARRY движка).
    Рука дилера переносится тоже и играет против тебя с первого раунда —
    это единственная известная величина в момент решения об удвоении."""
    p, d = s.actors[PLAYER], s.actors[DEALER]
    pv, dv = _hand_value(p.items), _hand_value(d.items)
    diff = pv - dv
    pit = " ".join(NAME[i] for i in p.items) or "—"
    dit = " ".join(NAME[i] for i in d.items) or "—"
    print(f"\n  перенос в следующую игру:")
    print(f"    ты     [{BOLD(pit)}]  ценность {pv:.0f}")
    print(f"    дилер  [{BOLD(dit)}]  ценность {dv:.0f}")
    print(f"    Δ = {BOLD(f'{diff:+.0f}')}")
    if diff <= -CARRY_WARN:
        print(RED("  ⚠ дилер уносит заметно более сильную руку — удвоение рискованнее обычного"))
    elif diff >= CARRY_WARN:
        print(GRN("  ✔ перевес по предметам у тебя — хорошая точка для удвоения"))
    sess.event(f"carry report: player={pv:.0f} dealer={dv:.0f} diff={diff:+.0f}")


def mid_reload(sess: Session) -> None:
    """Труба опустела, оба живы: HP сохраняются, труба и предметы заново."""
    render(sess, footer="\n  ── Труба пуста. Перезарядка (HP сохраняются). ──\n")
    live = ask_int(sess, "сколько БОЕВЫХ загрузили")
    blank = ask_int(sess, "сколько ХОЛОСТЫХ")
    pit = ask_items(sess, "ВСЕ твои предметы теперь")
    dit = ask_items(sess, "ВСЕ предметы дилера теперь")
    sess.state = real_reload(sess.state, live, blank, pit, dit, player_first=True)
    sess.steps = []
    sess.last = f"перезарядка: {live}L/{blank}B"
    sess.event(f"перезарядка: {live}L/{blank}B")
    sess.log.write("RELOAD", dump_state(sess.state))


# ------------------------- главный цикл -------------------------

def main() -> None:
    log = Log()
    sess = Session(log=log)
    clear_screen()
    print(__doc__)
    print(f"  подробный лог пишется в: {BOLD(log.path)}\n")
    sess.game = ask_int(sess, "номер игры", 1)
    sess.round = ask_int(sess, "номер раунда", 1)
    log.write(f"SESSION START game={sess.game} round={sess.round}")
    setup_round(sess, first_ever=True)

    while True:
        s = sess.state

        if s.actors[PLAYER].hp <= 0:
            render(sess)
            print(RED(BOLD("\n  💀 Ты мёртв. Double or Nothing окончен — всё потеряно.")))
            log.write("PLAYER DEAD — session over", dump_state(s))
            if ask_bool(sess, "начать заново с игры 1", True):
                sess.game, sess.round = 1, 1
                setup_round(sess, first_ever=False)
                continue
            print(f"\n  лог сохранён: {log.path}")
            return

        if s.actors[DEALER].hp <= 0:
            render(sess)
            if sess.round < ROUNDS_PER_GAME:
                print(GRN(BOLD(f"\n  ✔ Дилер убит. Раунд {sess.round} за тобой.")))
                log.write(f"ROUND {sess.round} WON", dump_state(s))
                sess.round += 1
            else:
                print(GRN(BOLD(f"\n  🎉 Дилер убит. ИГРА {sess.game} выиграна! "
                               f"Предметы переносятся в игру {sess.game + 1}.")))
                log.write(f"GAME {sess.game} WON", dump_state(s))
                carry_report(sess, s)
                if not ask_bool(sess, "удваиваем (следующая игра)", True):
                    print(f"\n  забрал выигрыш. лог: {log.path}")
                    return
                sess.game += 1
                sess.round = 1
            setup_round(sess, first_ever=False)
            continue

        if s.total() == 0:
            mid_reload(sess)
            continue

        if s.turn == PLAYER:
            player_turn(sess)
        else:
            dealer_turn(sess)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n  выход.")
