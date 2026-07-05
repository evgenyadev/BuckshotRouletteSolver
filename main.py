"""
Interactive Buckshot Roulette (Double or Nothing) driver — TUI version.

Run:  python3 play.py

The driver does NOT contain any game logic: on your turn it shows ALL legal
actions, ranked by the engine (1 = best), with a score for each. The choice is
yours — arrows Up/Down + Enter, or a number + Enter. The engine only advises;
if you think it's wrong — play your own move, the state will still update
honestly from your observations (real_shot / real_use / real_reload).

Interface: the screen is redrawn in full each time, all current information is
always on one screen + a feed of recent events. A detailed log of every action
and full state dumps are written to buckshot_YYYYMMDD_HHMMSS.log.

The game is played start to finish: game N, rounds 1..3. Winning the 3rd round
-> a new game (items carry over, the engine is told carry). HP at the start of
a round is not asked — both start at max.

Item codes (case-insensitive):
  g magnifying glass   c cigarettes   b beer         s handsaw
  h handcuffs          i inverter     a adrenaline    p burner phone
  m expired medicine

Quick answers:
  l / b = live / blank            y / n = yes / no
Dealer's turn: sm (shot you) | ss (shot self) | u <code> (used an item)
HP correction (missed an event): hp on the dealer's turn, f in your own turn menu.
Phone input matches the game's own numbering: `5 b` = "shell #5 is blank"
(current shell = #1).
Empty input = the default option (in [brackets]).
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

DEPTH = 18   # rounds with big hands need 18+; past ~14 the tree usually gets
             # exhausted and going deeper is barely worth it
ROUNDS_PER_GAME = 3

CODE = {
    "g": Item.MAGNIFYING_GLASS, "c": Item.CIGARETTES, "b": Item.BEER,
    "s": Item.HANDSAW, "h": Item.HANDCUFFS, "i": Item.INVERTER,
    "a": Item.ADRENALINE, "p": Item.BURNER_PHONE, "m": Item.EXPIRED_MEDICINE,
}
NAME = {v: k for k, v in CODE.items()}
ITEM_NAME = {
    Item.MAGNIFYING_GLASS: "magnifying glass", Item.CIGARETTES: "cigarettes", Item.BEER: "beer",
    Item.HANDSAW: "handsaw", Item.HANDCUFFS: "handcuffs", Item.INVERTER: "inverter",
    Item.ADRENALINE: "adrenaline", Item.BURNER_PHONE: "burner phone",
    Item.EXPIRED_MEDICINE: "expired medicine",
}

# ------------------------- ANSI -------------------------

def _ansi_ok() -> bool:
    if os.name == "nt":
        os.system("")            # enables VT processing in newer Windows consoles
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


# ------------------------- log -------------------------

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
    """Full state dump for debugging."""
    out = [f"tube {s.live}L/{s.blank}B (total {s.total()})  turn={'PLAYER' if s.turn == PLAYER else 'DEALER'}"
           f"  saw={s.saw_active} parity={s.invert_parity} actual={s.current_actual} carry={s.carry}"]
    for who, tag in ((PLAYER, "PLAYER"), (DEALER, "DEALER")):
        a = s.actors[who]
        items = " ".join(NAME[i] for i in a.items) or "-"
        out.append(f"  {tag}: hp={a.hp}/{s.max_hp} items=[{items}] cuffed={a.cuffed}"
                   f" just_uncuffed={a.just_uncuffed} known_current={a.known_current}"
                   f" phone={a.phone} pending={a.pending_phone}")
    out.append(f"  p_live(PLAYER)={s.p_live(PLAYER):.3f}  p_live(DEALER)={s.p_live(DEALER):.3f}")
    return "\n".join(out)


# ------------------------- session -------------------------

@dataclass
class Session:
    log: Log
    game: int = 1
    round: int = 1
    state: GameState | None = None
    steps: list = field(default_factory=list)   # steps completed THIS turn
    last: str = ""                              # summary of the previous turn (one line)

    def event(self, text: str) -> None:
        """Game history — logged to file only, never shown on screen."""
        self.log.write(f"EVENT: {text}")

    def step_done(self, text: str) -> None:
        self.steps.append(text)
        self.event(text)

    def turn_over(self, text: str) -> None:
        self.steps.clear()
        self.last = text
        self.event(text)


# ------------------------- rendering -------------------------

def _hp_bar(hp: int, mx: int) -> str:
    hp = max(0, hp)
    return GRN("█" * hp) + DIM("░" * max(0, mx - hp))

def _intel_line(s: GameState) -> str:
    """What the player reliably knows about the shells (glass/phone/deduction)."""
    parts = []
    ec = s.effective_current(PLAYER)
    if ec is not None:
        parts.append("current=" + (RED("LIVE") if ec else CYN("BLANK")))
    for off in sorted(s.actors[PLAYER].phone):
        v = s.actors[PLAYER].phone[off]
        parts.append(f"#{off + 1}=" + (RED("LIVE") if v else CYN("BLANK")))
    return "  ".join(parts)

def render(sess: Session, footer: str = "", pending: str = "") -> None:
    s = sess.state
    p, d = s.actors[PLAYER], s.actors[DEALER]
    w = 62
    clear_screen()
    title = f" BUCKSHOT ROULETTE · game {sess.game} · round {sess.round}/{ROUNDS_PER_GAME} "
    print(BOLD("┌" + title.center(w, "─") + "┐"))

    pl = s.p_live(PLAYER)
    shells = f"tube: {RED(str(s.live) + 'L')}/{CYN(str(s.blank) + 'B')} ({s.total()})"
    print(f"  {shells}   p(live)={BOLD(f'{pl:.2f}')}")

    intel = _intel_line(s)
    if intel:
        print(f"  intel: {intel}")

    flags = []
    if s.saw_active:
        flags.append(YEL("saw active"))
    if s.invert_parity % 2:
        flags.append(YEL("inverter pending on current shell"))
    if d.cuffed:
        flags.append(GRN("dealer is cuffed"))
    if p.cuffed:
        flags.append(RED("you are cuffed"))
    if d.pending_phone:
        flags.append(RED(f"dealer knows {len(d.pending_phone)} shell(s) from their phone"))
    if flags:
        print("  " + "  ".join(flags))

    pit = " ".join(NAME[i] for i in p.items) or "—"
    dit = " ".join(NAME[i] for i in d.items) or "—"
    print()
    print(f"  YOU     {_hp_bar(p.hp, s.max_hp)} {p.hp}/{s.max_hp}   items: {BOLD(pit)}")
    print(f"  DEALER  {_hp_bar(d.hp, s.max_hp)} {d.hp}/{s.max_hp}   items: {BOLD(dit)}")
    print()
    if sess.last:
        print(DIM(f"  last turn: {sess.last}"))

    print(DIM("├" + "─" * w + "┤"))
    who = GRN(BOLD("  YOUR TURN")) if s.turn == PLAYER else RED(BOLD("  DEALER'S TURN"))
    print(who)
    for i, done in enumerate(sess.steps, 1):
        print(GRN("  ✓ ") + DIM(f"{i}. ") + done)
    if pending:
        n = len(sess.steps) + 1
        print(YEL(BOLD("  ➤ ")) + DIM(f"{n}. ") + pending)
    print(DIM("└" + "─" * w + "┘"))
    if footer:
        print(footer)


# ------------------------- input primitives -------------------------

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
            print("  need a number")

def ask_bool(sess: Session, prompt: str, default: bool | None = None) -> bool:
    d = None if default is None else ("y" if default else "n")
    while True:
        v = ask(sess, prompt + " (y/n)", d).lower()
        if v in ("y", "yes", "1"):
            return True
        if v in ("n", "no", "0"):
            return False

def ask_live(sess: Session, prompt: str) -> bool:
    while True:
        v = ask(sess, prompt + " (l=live / b=blank)").lower()
        if v in ("l", "live"):
            return True
        if v in ("b", "blank"):
            return False


def _current_possible(s: GameState, was_live: bool) -> bool:
    """Could the current shell turn out to be `was_live` according to the
    model: recorded knowledge (glass/phone/deduction) and counters, accounting
    for inverter parity. False = either a typo, or the model has diverged from
    reality."""
    t = _known_truth(s)
    if t is not None:
        return t == was_live
    pl, pb = _joint_pool(s)
    orig = was_live ^ (s.invert_parity % 2 == 1)     # type BEFORE the inverter flip
    return (pl > 0) if orig else (pb > 0)


def _resync_current(sess: Session, s: GameState, was_live: bool) -> None:
    """Reality contradicts the model: clear knowledge about the current shell
    (some previous input was wrong) and, if the counters don't allow the
    outcome, correct them with a minimal swap. Mutates s in place."""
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
    """ask_live + desync guard: an outcome impossible per the model is not
    accepted silently. Either we re-ask (typo), or we consciously resync the
    model with reality."""
    while True:
        v = ask_live(sess, prompt)
        if _current_possible(s, v):
            return v
        t = _known_truth(s)
        know = "unknown" if t is None else ("live" if t else "blank")
        print(RED("  ⚠ impossible according to the model")
              + DIM(f"  (tube {s.live}L/{s.blank}B, current per model: {know},"
                    f" parity={s.invert_parity % 2})"))
        if ask_bool(sess, "is this what really happened? (y = accept and resync, "
                          "n = typo, ask again)", False):
            _resync_current(sess, s, v)
            return v

def ask_items(sess: Session, prompt: str) -> list[Item]:
    v = ask(sess, prompt + " (codes separated by spaces, empty = none)", "")
    out: list[Item] = []
    for tok in v.split():
        tok = tok.lower()
        if tok in CODE:
            out.append(CODE[tok])
        else:
            print(f"  ignoring unknown code: {tok}")
    return out

def ask_phone(sess: Session, s: GameState) -> tuple[int, bool]:
    """Input using the game's own numbering: `5 b` = "shell #5 is blank"
    (current shell = #1)."""
    hi = s.total()
    while True:
        toks = ask(sess, "phone: shell number and result (e.g. '5 b')").lower().split()
        n: int | None = None
        v: bool | None = None
        for t in toks:
            if t.isdigit():
                n = int(t)
            elif t in ("l", "live"):
                v = True
            elif t in ("b", "blank"):
                v = False
        if n is None:
            print("  need a shell number (current = #1)")
            continue
        if not (2 <= n <= hi):
            print(f"  number must be in range 2..{hi} (current = #1, the phone never names it)")
            continue
        if v is None:
            v = ask_live(sess, f"shell #{n}")
        return n, v

def ask_observation(sess: Session, it: Item, actor: int, s: GameState):
    """Observation for item `it` used by `actor`.
    The dealer's private reveals (glass/phone) are not observable -> None."""
    who = "" if actor == PLAYER else " dealer's"
    if it is Item.MAGNIFYING_GLASS:
        return ask_live_checked(sess, "the magnifying glass showed", s) if actor == PLAYER else None
    if it is Item.BURNER_PHONE:
        return ask_phone(sess, s) if actor == PLAYER else None
    if it is Item.BEER:
        return ask_live_checked(sess, f"{who} beer ejected a shell that was".strip(), s)
    if it is Item.EXPIRED_MEDICINE:
        return ask_bool(sess, f"did{who} the medicine work (+2 HP)? otherwise -1")
    return None


# ------------------------- keys and menus -------------------------

def _read_key() -> str:
    """A single keypress: 'up'/'down'/'enter'/'backspace' or the raw char."""
    if os.name == "nt":
        import msvcrt
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):                       # special key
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
        # IMPORTANT: os.read, not sys.stdin.read — otherwise Python buffers
        # the tail of the escape sequence and select() won't see it.
        ch = os.read(fd, 1).decode(errors="ignore")
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch == "\x1b":                                 # possibly an arrow key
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
    hint = "  choose: ↑/↓ + Enter  or  number + Enter   (f = fix HP)"
    if buf:
        hint += f"   typed: {BOLD(buf)}"
    lines.append(DIM(hint))
    return "\n".join(lines)


def choose_ranked(sess: Session, ranked: list) -> "Action | None":
    """Menu of all legal moves (1 = best per the engine). Arrows/number + Enter.
    Returns the chosen Action; None = HP correction requested (f key)."""
    best_v = ranked[0][1]
    labels = []
    for i, (a, v) in enumerate(ranked):
        delta = "" if i == 0 else DIM(f"  ({v - best_v:+.1f} vs best)")
        tag = GRN(" ← engine pick") if i == 0 else ""
        denial = YEL(" [denial: burn it so they can't steal it]") if is_denial_use(sess.state, a) else ""
        labels.append(f"{i + 1}. {_imperative(a)}{denial}   {DIM(f'score {v:+.1f}')}{delta}{tag}")

    if not sys.stdin.isatty():                           # pipe/test: number only
        render(sess, footer=_menu_footer(labels, 0, ""))
        while True:
            v = ask(sess, f"your move (1..{len(ranked)}, f = fix HP)", "1")
            if v.lower() == "f":
                return None
            try:
                n = int(v)
            except ValueError:
                n = 0
            if 1 <= n <= len(ranked):
                return ranked[n - 1][0]
            print(f"  need a number in range 1..{len(ranked)} or f")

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
            return None                                  # signal: fix HP
        elif k and k.isdigit():
            buf += k
            if 1 <= int(buf) <= len(ranked):
                sel = int(buf) - 1
            elif len(buf) >= len(str(len(ranked))):      # garbage — reset
                buf = ""
        elif k == "enter":
            if buf and 1 <= int(buf) <= len(ranked):
                sel = int(buf) - 1
            return ranked[sel][0]


# ------------------------- turns -------------------------

def _lb(v: bool) -> str:
    return RED("live") if v else CYN("blank")

def someone_dead(s: GameState) -> bool:
    return s.actors[PLAYER].hp <= 0 or s.actors[DEALER].hp <= 0

def fix_hp_prompt(sess: Session) -> None:
    """Manual HP correction — for when you missed an event (dealer's medicine,
    etc.) and the model has diverged from reality. More honest than a fake
    shot."""
    s = sess.state
    who = ask(sess, "whose HP to fix (p=yours / d=dealer's, empty = cancel)", "").lower()
    if who not in ("p", "d"):
        return
    idx = PLAYER if who == "p" else DEALER
    cur = s.actors[idx].hp
    val = ask_int(sess, f"new HP value (currently {cur}, max {s.max_hp})")
    s.actors[idx].hp = val
    tag = "your" if idx == PLAYER else "dealer's"
    sess.step_done(f"fix: {tag} HP {cur} → {val}")
    sess.log.write(f"FIX HP: {'PLAYER' if idx == PLAYER else 'DEALER'} {cur} -> {val}",
                   dump_state(s))

def _imperative(a) -> str:
    """The recommendation as an instruction: what to physically do in the game."""
    if a.kind is Act.SHOOT_SELF:
        return "SHOOT YOURSELF"
    if a.kind is Act.SHOOT_OPP:
        return "SHOOT THE DEALER"
    if a.item is Item.ADRENALINE:
        return f"ADRENALINE: steal \"{ITEM_NAME[a.steal]}\" from the dealer and use it"
    return f"USE {ITEM_NAME[a.item].upper()}"

def player_turn(sess: Session) -> None:
    """Your turn: the engine ranks ALL legal actions (1 = best), you choose
    any of them — with arrows or a number. Completed steps of the turn stay on
    screen marked with ✓."""
    sess.steps = []
    while True:
        render(sess, pending=DIM(f"computing options (depth {DEPTH})…"))
        s = sess.state
        ranked = ranked_moves(s, depth=DEPTH)
        sess.log.write("RANKED: " + " | ".join(
            f"{i + 1}. {a} ({v:+.2f})" for i, (a, v) in enumerate(ranked)))
        a = choose_ranked(sess, ranked)
        if a is None:                                    # f: fix HP
            fix_hp_prompt(sess)
            if someone_dead(sess.state):
                return
            continue
        rank = next(i for i, (x, _) in enumerate(ranked) if x == a) + 1
        v = ranked[rank - 1][1]
        sess.log.write(f"CHOICE: rank {rank}/{len(ranked)} {a} (eval {v:+.2f})"
                       + ("" if rank == 1 else "  [deviated from recommendation]"))
        render(sess, pending=f"{BOLD(YEL(_imperative(a)))}   "
               + DIM(f"(your choice: #{rank} of {len(ranked)}, score {v:+.1f})"))

        if a.kind is not Act.USE:
            target = "YOURSELF" if a.kind is Act.SHOOT_SELF else "THE DEALER"
            was_live = ask_live_checked(sess, f"the shot at {target} turned out to be", s)
            sess.state = real_shot(s, at_self=(a.kind is Act.SHOOT_SELF), was_live=was_live)
            sess.log.write("STATE after shot:", dump_state(sess.state))
            if not was_live and a.kind is Act.SHOOT_SELF:
                # blank into self: the turn CONTINUES — the step stays on the checklist
                sess.step_done(f"shot yourself — {_lb(was_live)} (turn continues)")
                if sess.state.total() == 0 or someone_dead(sess.state):
                    return
                continue
            sess.turn_over(f"you shot {target.lower()} — {_lb(was_live)}")
            return

        applied = a.steal if a.item is Item.ADRENALINE else a.item
        obs = ask_observation(sess, applied, PLAYER, s)
        sess.state = real_use(s, PLAYER, a.item, observed=obs, steal=a.steal)
        label = f"adrenaline → {ITEM_NAME[a.steal]}" if a.item is Item.ADRENALINE else ITEM_NAME[a.item]
        sess.step_done(f"used: {label}" + _obs_suffix(applied, obs))
        sess.log.write(f"USE by PLAYER: {a} obs={obs}", dump_state(sess.state))
        if sess.state.total() == 0 or someone_dead(sess.state):
            return

def _obs_suffix(it: Item, obs) -> str:
    if obs is None:
        return ""
    if it is Item.MAGNIFYING_GLASS:
        return f" — {_lb(obs)}"
    if it is Item.BEER:
        return f" — came out {_lb(obs)}"
    if it is Item.BURNER_PHONE:
        n, v = obs
        return f" — shell #{n} {_lb(v)}"
    if it is Item.EXPIRED_MEDICINE:
        return " — worked (+2)" if obs else " — didn't work (−1)"
    return ""

def dealer_turn(sess: Session) -> None:
    """Dealer's turn: you enter their actions one at a time, they accumulate
    on screen marked with ✓."""
    sess.steps = []
    hint = ("what did the dealer do?  " + BOLD("sm") + "=shot you  "
            + BOLD("ss") + "=shot self  " + BOLD("u <code>") + "=used item  "
            + BOLD("hp") + "=fix HP")
    while True:
        render(sess, pending=hint)
        s = sess.state
        cmd = ask(sess, "dealer").lower().split()
        if not cmd:
            continue
        head = cmd[0]

        if head in ("ss", "self", "shoot-self"):
            was_live = ask_live_checked(sess, "the shot at THEMSELVES turned out to be", s)
            sess.state = real_shot(s, at_self=True, was_live=was_live)
            sess.log.write("STATE after dealer self-shot:", dump_state(sess.state))
            if not was_live:
                sess.step_done(f"dealer shot themselves — {_lb(was_live)} (turn stays with them)")
                if sess.state.total() == 0 or someone_dead(sess.state):
                    return
                continue
            sess.turn_over(f"dealer shot themselves — {_lb(was_live)}")
            return

        if head in ("sm", "so", "me", "shoot-me", "shoot-opp"):
            was_live = ask_live_checked(sess, "the shot at YOU turned out to be", s)
            sess.state = real_shot(s, at_self=False, was_live=was_live)
            sess.turn_over(f"dealer shot AT YOU — {_lb(was_live)}")
            sess.log.write("STATE after dealer shot at player:", dump_state(sess.state))
            return

        if head in ("u", "use"):
            if len(cmd) < 2 or cmd[1] not in CODE:
                print("  specify an item code: u p / u s / …")
                continue
            it = CODE[cmd[1]]
            if it not in s.actors[DEALER].items:
                print(f"  (the model doesn't have \"{ITEM_NAME[it]}\" in the dealer's hand — resyncing with reality)")
                sess.log.write(f"SYNC: dealer used {it} not present in model hand")
            steal = None
            if it is Item.ADRENALINE:
                codes = " ".join(NAME[i] for i in s.actors[PLAYER].items) or "—"
                print(f"  what did the dealer steal from you? available: {codes}")
                tok = ask(sess, "stolen (code)").lower()
                if tok not in CODE:
                    print("  unknown code — skipping")
                    continue
                steal = CODE[tok]
            applied = steal if steal is not None else it
            obs = ask_observation(sess, applied, DEALER, s)
            sess.state = real_use(s, DEALER, it, observed=obs, steal=steal)
            label = f"adrenaline → {ITEM_NAME[steal]}" if steal is not None else ITEM_NAME[it]
            sess.step_done(f"dealer used: {label}" + _obs_suffix(applied, obs))
            sess.log.write(f"USE by DEALER: {it} steal={steal} obs={obs}", dump_state(sess.state))
            if sess.state.total() == 0 or someone_dead(sess.state):
                return
            continue

        if head in ("hp", "fix"):
            fix_hp_prompt(sess)
            if someone_dead(sess.state):
                return
            continue

        print("  didn't understand. examples: sm / ss / u p / hp")


# ------------------------- rounds and reloads -------------------------

def setup_round(sess: Session, first_ever: bool) -> None:
    """Start of a round: both HP = max, full input of the tube and items.
    carry is set automatically on the winning (3rd) round of a game."""
    header = (f"\n  ── GAME {sess.game} · ROUND {sess.round}/{ROUNDS_PER_GAME} · new round ──\n"
              + DIM("  both HP = round max, list ALL items from scratch\n"))
    clear_screen()
    print(BOLD(f"  BUCKSHOT ROULETTE · log: {sess.log.path}"))
    print(header)

    default_max = sess.state.max_hp if sess.state is not None else 4
    mx = ask_int(sess, "max HP this round", default_max)
    live = ask_int(sess, "live shells in the tube", 2)
    blank = ask_int(sess, "blanks", 2)
    pit = ask_items(sess, "ALL your items")
    dit = ask_items(sess, "ALL dealer's items")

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
    sess.event(f"round {sess.round}/{ROUNDS_PER_GAME} of game {sess.game}: "
               f"{live}L/{blank}B, HP {mx}/{mx}" + ("  [carry]" if carry else ""))
    sess.log.write(f"ROUND START game={sess.game} round={sess.round} carry={carry}",
                   dump_state(sess.state))

CARRY_WARN = 60.0    # |Δ| >= two strong items — call it out explicitly

def carry_report(sess: Session, s: GameState) -> None:
    """What both sides carry into the next game (per the engine's _ITEM_CARRY
    scale). The dealer's hand carries over too and plays against you starting
    from round 1 — it's the only known quantity at the moment you decide
    whether to double or not."""
    p, d = s.actors[PLAYER], s.actors[DEALER]
    pv, dv = _hand_value(p.items), _hand_value(d.items)
    diff = pv - dv
    pit = " ".join(NAME[i] for i in p.items) or "—"
    dit = " ".join(NAME[i] for i in d.items) or "—"
    print(f"\n  carrying into the next game:")
    print(f"    you     [{BOLD(pit)}]  value {pv:.0f}")
    print(f"    dealer  [{BOLD(dit)}]  value {dv:.0f}")
    print(f"    Δ = {BOLD(f'{diff:+.0f}')}")
    if diff <= -CARRY_WARN:
        print(RED("  ⚠ the dealer is carrying a noticeably stronger hand — doubling is riskier than usual"))
    elif diff >= CARRY_WARN:
        print(GRN("  ✔ you have the item advantage — a good point to double"))
    sess.event(f"carry report: player={pv:.0f} dealer={dv:.0f} diff={diff:+.0f}")


def mid_reload(sess: Session) -> None:
    """The tube is empty, both alive: HP is preserved, tube and items reset."""
    render(sess, footer="\n  ── Tube empty. Reloading (HP preserved). ──\n")
    live = ask_int(sess, "how many LIVE shells were loaded")
    blank = ask_int(sess, "how many BLANKS")
    pit = ask_items(sess, "ALL your items now")
    dit = ask_items(sess, "ALL dealer's items now")
    sess.state = real_reload(sess.state, live, blank, pit, dit, player_first=True)
    sess.steps = []
    sess.last = f"reload: {live}L/{blank}B"
    sess.event(f"reload: {live}L/{blank}B")
    sess.log.write("RELOAD", dump_state(sess.state))


# ------------------------- main loop -------------------------

def main() -> None:
    log = Log()
    sess = Session(log=log)
    clear_screen()
    print(__doc__)
    print(f"  detailed log is being written to: {BOLD(log.path)}\n")
    sess.game = ask_int(sess, "game number", 1)
    sess.round = ask_int(sess, "round number", 1)
    log.write(f"SESSION START game={sess.game} round={sess.round}")
    setup_round(sess, first_ever=True)

    while True:
        s = sess.state

        if s.actors[PLAYER].hp <= 0:
            render(sess)
            print(RED(BOLD("\n  💀 You're dead. Double or Nothing is over — everything lost.")))
            log.write("PLAYER DEAD — session over", dump_state(s))
            if ask_bool(sess, "start over from game 1", True):
                sess.game, sess.round = 1, 1
                setup_round(sess, first_ever=False)
                continue
            print(f"\n  log saved: {log.path}")
            return

        if s.actors[DEALER].hp <= 0:
            render(sess)
            if sess.round < ROUNDS_PER_GAME:
                print(GRN(BOLD(f"\n  ✔ Dealer killed. Round {sess.round} is yours.")))
                log.write(f"ROUND {sess.round} WON", dump_state(s))
                sess.round += 1
            else:
                print(GRN(BOLD(f"\n  🎉 Dealer killed. GAME {sess.game} won! "
                               f"Items carry over into game {sess.game + 1}.")))
                log.write(f"GAME {sess.game} WON", dump_state(s))
                carry_report(sess, s)
                if not ask_bool(sess, "double up (next game)", True):
                    print(f"\n  cashed out. log: {log.path}")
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
        print("\n  bye.")
