"""
Buckshot Roulette — Double or Nothing solver (полный rewrite).

Архитектура
-----------
ActorState  — абстракция участника (игрок / дилер). У КАЖДОГО своё приватное
              знание: known_current (результат СВОЕЙ лупы) и phone (результаты
              СВОЕГО телефона, offset -> is_live). HP, предметы, наручники.
GameState   — общая (публичная) часть: счётчики live/blank в трубе (оба игрока
              их видят и одинаково обновляют), parity инвертора на текущем
              патроне, пила, чей ход.
              current_actual — служебное поле поиска: "сэмплированная" истина
              текущего патрона внутри ветки chance-node. Политики акторов его
              НЕ читают (иначе утечка информации); его читает только резолвер.

Слои
----
1) apply_action(state, action) -> [(prob, new_state)]
   Честный движок правил. Все случайные события (выстрел неизвестным патроном,
   лупа, пиво, телефон, просроченные таблетки) — chance-nodes с ветвлением.
2) dealer_policy(state) — детерминированная модель дилера DoN (приближение
   декомпилированного AI). Читает только то, что дилер реально видит.
3) search(state, depth) — expectimax, эксплуатирующий фиксированную политику
   дилера (не worst-case). Транспозиционный кэш по каноническому ключу.
4) best_move(state, depth) — публичный API: лучший СЛЕДУЮЩИЙ ход.
   Предметы не завершают ход: применяй к реальному состоянию (real_* хелперы)
   и вызывай снова, пока не получишь SHOOT_*.

Исправленные гэпы Java-версии
-----------------------------
* Инвертор корректирует счётчики live/blank в момент флипа (раньше портил
  posterior всей трубы после выстрела).
* Инвертор разрешён на НЕИЗВЕСТНОМ патроне (invert_parity: p -> 1-p), при
  выстреле декрементируется противоположный счётчик.
* Лупа/пиво/телефон/таблетки — настоящие chance-nodes в поиске.
* Телефон: сдвиг оффсетов после выстрела/пива, промоушен offset 1 в известный
  текущий патрон (синергия пиво+телефон работает).
* Наручники: анти-чейн (нельзя надеть повторно, пока оппонент не отыграл
  полноценный ход) через just_uncuffed.
* Адреналин: украденный предмет применяется НЕМЕДЛЕННО (составное действие),
  цель кражи фильтруется по применимости в текущем состоянии.
* Пиво доступно поиску как альтернатива self-shot (строго безопаснее при
  p<0.5); пила рассматривается и на вероятном live, не только на гарантированном.
* Знания асимметричны: дилерская лупа делает патрон известным ДИЛЕРУ, но не
  игроку (в поиске — ветвление по belief игрока, внутри ветки дилер "знает").

Телефон дилера (моделируется)
-----------------------------
* В ПОИСКЕ: dealer_policy использует телефон; reveal — chance-node по
  объединённому пулу (см. ниже), знание кладётся в dealer.phone и дальше
  эксплуатируется политикой через effective_current/p_live(DEALER).
* В РЕАЛЬНОЙ ИГРЕ: игрок не видит, что показал дилерский телефон. real_use
  фиксирует ФАКТ знания как pending_phone = (возможные оффсеты, протухшие
  слоты). Оффсеты сдвигаются вместе с трубой (_advance_chamber); слот,
  доехавший до текущего патрона (0) и ушедший из трубы, протухает. Разрешение —
  ленивым chance-узлом в search() на первом же узле решения дилера.
* Согласованность вероятностей: как только в ветке появляется приватная
  правда дилера о будущих патронах, взвешивать текущий патрон по belief
  ИГРОКА нельзя (возникнут противоречивые ветки). sample_current и reveal'ы
  взвешиваются по ОБЪЕДИНЁННОМУ пулу (_joint_pool): счётчики минус все
  зафиксированные знания обеих сторон. Пока у дилера нет приватных знаний,
  объединённый пул тождественен пулу игрока — прежнее поведение сохранено.

Ограничения (осознанные)
------------------------
* Перезарядка раунда (shells==0) не разворачивается — лист с eval по HP.
* dealer_policy — приближение; DoN-дилер местами тоньше.
* Поведение реального дилера не используется для байесовского вывода о его
  знаниях (напр., уверенный self-shot не повышает веру, что он знал blank).
* Утечка приватных знаний дилера в узлы решения игрока закрыта «слепым
  argmax»: при наличии у дилера конкретных приватных знаний ход игрока
  выбирается по затёртому состоянию (знания -> pending, т.е. матожидание по
  информационному множеству), а оценивается по истинной ветке. Ветки одного
  информационного множества затираются в одно состояние и шарят селекционный
  подпоиск через TT. Остаточные приближения: веса pending не обновляются по
  поведению дилера; редкий угол parity+материализация после чужой лупы
  затирается грубо (актуал сбрасывается без восстановления parity).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

# ============================ Базовые типы ============================

class Item(Enum):
    MAGNIFYING_GLASS = auto()   # раскрыть текущий патрон (приватно)
    CIGARETTES = auto()         # +1 HP (кап maxHp)
    BEER = auto()               # выбросить текущий патрон (публично видно какой), ход не кончается
    HANDSAW = auto()            # следующий выстрел = 2 урона
    HANDCUFFS = auto()          # оппонент пропускает ход (анти-чейн)
    INVERTER = auto()           # флип текущего патрона live<->blank
    ADRENALINE = auto()         # украсть предмет оппонента и применить НЕМЕДЛЕННО
    BURNER_PHONE = auto()       # раскрыть случайный НЕ-текущий патрон (приватно)
    EXPIRED_MEDICINE = auto()   # 50%: +2 HP, 50%: -1 HP


class Act(Enum):
    SHOOT_SELF = auto()
    SHOOT_OPP = auto()
    USE = auto()


@dataclass(frozen=True)
class Action:
    kind: Act
    item: Optional[Item] = None
    steal: Optional[Item] = None   # для ADRENALINE: что красть (и сразу применить)

    def __str__(self) -> str:
        if self.kind is Act.USE:
            if self.item is Item.ADRENALINE:
                return f"USE ADRENALINE -> steal+use {self.steal.name}"
            return f"USE {self.item.name}"
        return "SHOOT_OPPONENT" if self.kind is Act.SHOOT_OPP else "SHOOT_SELF"


SHOOT_SELF = Action(Act.SHOOT_SELF)
SHOOT_OPP = Action(Act.SHOOT_OPP)


PLAYER, DEALER = 0, 1

# ============================ Состояние ============================

@dataclass
class ActorState:
    hp: int
    items: List[Item] = field(default_factory=list)
    cuffed: bool = False           # пропустит свой следующий ход
    just_uncuffed: bool = False    # только что отсидел наручники -> нельзя надеть снова
    known_current: Optional[bool] = None          # приватное знание текущего патрона
    phone: Dict[int, bool] = field(default_factory=dict)  # offset>=1 -> is_live (приватно)
    # Неразрешённые reveal'ы СВОЕГО телефона, не наблюдаемые оппонентом
    # (реальный дилер): список (возможные оффсеты, число протухших слотов).
    # Оффсет 0 = "reveal мог быть про текущий патрон" (слот доехал до дула).
    pending_phone: List[Tuple[Tuple[int, ...], int]] = field(default_factory=list)

    def clone(self) -> "ActorState":
        a = ActorState(self.hp, list(self.items), self.cuffed, self.just_uncuffed,
                       self.known_current, dict(self.phone), list(self.pending_phone))
        return a


@dataclass
class GameState:
    live: int                      # публичный счётчик боевых в трубе (включая текущий)
    blank: int                     # публичный счётчик холостых
    max_hp: int
    actors: List[ActorState]
    turn: int = PLAYER
    saw_active: bool = False
    invert_parity: int = 0         # число неразрешённых флипов текущего НЕИЗВЕСТНОГО патрона (mod 2)
    current_actual: Optional[bool] = None  # служебное поле поиска (истина внутри ветки)
    carry: bool = False            # предметы переносятся в следующую игру при победе
                                   # (граница ИГР: победный 3-й раунд; внутри игры — False)

    # -------- утилиты --------
    def clone(self) -> "GameState":
        return GameState(self.live, self.blank, self.max_hp,
                         [a.clone() for a in self.actors],
                         self.turn, self.saw_active, self.invert_parity, self.current_actual,
                         self.carry)

    def total(self) -> int:
        return self.live + self.blank

    def shot_damage(self) -> int:
        return 2 if self.saw_active else 1

    def opp(self, who: int) -> int:
        return 1 - who

    # -------- belief / знания --------
    def pool(self, who: int) -> Tuple[int, int]:
        """(live, blank) среди патронов, неизвестных актору who ИНДИВИДУАЛЬНО
        (текущий патрон тянется из этого пула)."""
        fl = sum(1 for v in self.actors[who].phone.values() if v)
        fb = sum(1 for v in self.actors[who].phone.values() if not v)
        return max(0, self.live - fl), max(0, self.blank - fb)

    def effective_current(self, who: int) -> Optional[bool]:
        """Что актор who знает о текущем патроне: прямое знание или дедукция
        из своего пула. Учитывает parity инвертора (инвертор публичен)."""
        k = self.actors[who].known_current
        if k is not None:
            return k  # знание хранится уже ПОСЛЕ применённых флипов
        pl, pb = self.pool(who)
        base: Optional[bool] = None
        if pl > 0 and pb == 0:
            base = True
        elif pb > 0 and pl == 0:
            base = False
        if base is None:
            return None
        return base ^ (self.invert_parity % 2 == 1)

    def p_live(self, who: int) -> float:
        """Субъективная вероятность 'текущий патрон боевой' для актора who."""
        ec = self.effective_current(who)
        if ec is not None:
            return 1.0 if ec else 0.0
        pl, pb = self.pool(who)
        tot = pl + pb
        if tot == 0:
            return 0.0
        p = pl / tot
        return 1.0 - p if self.invert_parity % 2 == 1 else p


# ============================ Резолвер правил ============================
# Все функции получают состояние, которое можно мутировать (клонируй снаружи),
# и возвращают список (prob, state) — chance-ветвление.

Branches = List[Tuple[float, GameState]]


def _known_truth(s: GameState) -> Optional[bool]:
    """Истина текущего патрона, если она уже зафиксирована чем-либо:
    сэмплом поиска или чьим-то достоверным знанием/дедукцией."""
    if s.current_actual is not None:
        return s.current_actual
    for who in (PLAYER, DEALER):
        ec = s.effective_current(who)
        if ec is not None:
            return ec
    return None


def _joint_pool(s: GameState) -> Tuple[int, int]:
    """(live, blank) среди патронов, не зафиксированных НИЧЬИМ знанием:
    счётчики минус объединение телефонов обеих сторон минус известный текущий.
    Это объективное распределение внутри ветки поиска, где все записанные
    знания — правда. Без приватных знаний дилера совпадает с пулом игрока."""
    fl = fb = 0
    seen = set()
    for a in s.actors:
        for off, v in a.phone.items():
            if off in seen:
                continue
            seen.add(off)
            if v:
                fl += 1
            else:
                fb += 1
    pl, pb = max(0, s.live - fl), max(0, s.blank - fb)
    t = _known_truth(s)
    if t is not None:
        # счётчики физические: вычитаем ОРИГИНАЛЬНЫЙ тип текущего (до флипов)
        orig = t ^ (s.invert_parity % 2 == 1)
        if orig:
            pl = max(0, pl - 1)
        else:
            pb = max(0, pb - 1)
    return pl, pb


def _offset_value_dist(s: GameState, actor: int, off: int) -> Tuple[Tuple[float, bool], ...]:
    """Распределение значения патрона на оффсете off, неизвестного актору.
    Если оппонент его знает (в ветке это правда) — значение фиксировано,
    иначе — маргинал объединённого пула."""
    other = s.actors[s.opp(actor)]
    if off in other.phone:
        return ((1.0, other.phone[off]),)
    pl, pb = _joint_pool(s)
    tot = pl + pb
    if tot == 0:
        return ((1.0, False),)
    p = pl / tot
    out = []
    if p > 0.0:
        out.append((p, True))
    if p < 1.0:
        out.append((1.0 - p, False))
    return tuple(out)


def _materialize(s: GameState, original_is_live: bool) -> None:
    """Зафиксировать истину текущего патрона. original — тип ДО флипов parity.
    Если parity нечётный, патрон физически конвертирован: правим счётчики."""
    actual = original_is_live ^ (s.invert_parity % 2 == 1)
    if s.invert_parity % 2 == 1:
        if actual:      # был blank, стал live
            s.blank -= 1
            s.live += 1
        else:           # был live, стал blank
            s.live -= 1
            s.blank += 1
    s.invert_parity = 0
    s.current_actual = actual


def sample_current(s: GameState) -> Branches:
    """Ветвление по истине текущего патрона. Веса — по объединённому пулу:
    внутри ветки все записанные знания (включая приватные дилерские) — правда,
    и истина текущего должна быть с ними согласована. Пока приватных знаний
    дилера нет, это тождественно belief'у игрока (прежнее поведение).
    Возвращает состояния с current_actual != None."""
    t = _known_truth(s)
    if t is not None:
        if s.current_actual is None:
            # знание есть, но актуал не зафиксирован; parity мог означать
            # физическую конверсию — материализуем корректно (правит счётчики)
            _materialize(s, original_is_live=(t ^ (s.invert_parity % 2 == 1)))
        return [(1.0, s)]
    pl, pb = _joint_pool(s)
    tot = pl + pb
    p = (pl / tot) if tot else 0.0
    if s.invert_parity % 2 == 1:
        p = 1.0 - p                           # parity: флип belief текущего
    out: Branches = []
    par_odd = s.invert_parity % 2 == 1
    if p > 0.0:
        b = s.clone()
        _materialize(b, original_is_live=(True ^ par_odd))   # original таков, что actual=live
        out.append((p, b))
    if p < 1.0:
        b = s.clone()
        _materialize(b, original_is_live=(False ^ par_odd))
        out.append((1.0 - p, b))
    return out


def _advance_chamber(s: GameState) -> None:
    """Текущий патрон покинул трубу (выстрел/пиво): сдвиг телефонных оффсетов,
    промоушен offset 1 в known_current, сброс parity/actual."""
    s.current_actual = None
    s.invert_parity = 0
    promoted_truth: Optional[bool] = None
    for a in s.actors:
        new_phone: Dict[int, bool] = {}
        promo: Optional[bool] = None
        for off, v in a.phone.items():
            if off == 1:
                promo = v
            elif off > 1:
                new_phone[off - 1] = v
        a.phone = new_phone
        a.known_current = promo
        if promo is not None:
            promoted_truth = promo          # телефон говорит правду
        if a.pending_phone:
            new_pend: List[Tuple[Tuple[int, ...], int]] = []
            for offs, dead in a.pending_phone:
                shifted: List[int] = []
                d = dead
                for off in offs:
                    if off == 0:
                        d += 1              # reveal был про ушедший патрон — протух
                    else:
                        shifted.append(off - 1)   # 1 -> 0: мог быть про НОВЫЙ текущий
                if shifted:
                    new_pend.append((tuple(shifted), d))
                # слотов не осталось -> знание полностью протухло, домен выбрасываем
            a.pending_phone = new_pend
    if promoted_truth is not None:
        s.current_actual = promoted_truth


def _end_shot_turn(s: GameState, actor: int, blank_into_self: bool) -> None:
    """Передача хода после выстрела (единственное, что завершает ход)."""
    if blank_into_self:
        s.turn = actor                       # холостой в себя -> ход остаётся
        return
    s.actors[actor].just_uncuffed = False    # актор отыграл полноценный ход
    o = s.opp(actor)
    if s.actors[o].cuffed:
        s.actors[o].cuffed = False
        s.actors[o].just_uncuffed = True
        s.turn = actor                       # оппонент пропускает
    else:
        s.turn = o


def resolve_shot(s: GameState, at_self: bool) -> Branches:
    actor = s.turn
    out: Branches = []
    for prob, b in sample_current(s):
        is_live = b.current_actual
        dmg = b.shot_damage()
        b.saw_active = False
        if is_live:
            b.live -= 1
            victim = actor if at_self else b.opp(actor)
            b.actors[victim].hp -= dmg
        else:
            b.blank -= 1
        _advance_chamber(b)
        _end_shot_turn(b, actor, blank_into_self=(not is_live and at_self))
        out.append((prob, b))
    return out


def resolve_item(s: GameState, item: Item, actor: int) -> Branches:
    """Применить предмет (ход НЕ завершается). Предмет должен быть уже изъят
    из руки вызывающим кодом (для адреналина — из руки оппонента)."""
    me = s.actors[actor]

    if item is Item.CIGARETTES:
        me.hp = min(s.max_hp, me.hp + 1)
        return [(1.0, s)]

    if item is Item.EXPIRED_MEDICINE:
        good = s.clone()
        good.actors[actor].hp = min(s.max_hp, good.actors[actor].hp + 2)
        bad = s.clone()
        bad.actors[actor].hp -= 1
        return [(0.5, good), (0.5, bad)]

    if item is Item.HANDSAW:
        s.saw_active = True
        return [(1.0, s)]

    if item is Item.HANDCUFFS:
        o = s.actors[s.opp(actor)]
        o.cuffed = True
        return [(1.0, s)]

    if item is Item.INVERTER:
        t = _known_truth(s)
        if t is None:
            s.invert_parity ^= 1             # флип belief: p -> 1-p
            return [(1.0, s)]
        # кто знал патрон ДО флипа (прямо или дедукцией) — знает и после:
        pre_eff = [s.effective_current(PLAYER), s.effective_current(DEALER)]
        if s.current_actual is None:         # фиксируем истину (правит счётчики при parity)
            _materialize(s, original_is_live=(t ^ (s.invert_parity % 2 == 1)))
        # физический флип: счётчики + актуал + знания
        if s.current_actual:
            s.live -= 1
            s.blank += 1
        else:
            s.blank -= 1
            s.live += 1
        s.current_actual = not s.current_actual
        for who in (PLAYER, DEALER):
            if pre_eff[who] is not None:
                s.actors[who].known_current = not pre_eff[who]   # флип публичен
        return [(1.0, s)]

    if item is Item.MAGNIFYING_GLASS:
        out: Branches = []
        for prob, b in sample_current(s):
            b.actors[actor].known_current = b.current_actual
            out.append((prob, b))
        return out

    if item is Item.BEER:
        out = []
        for prob, b in sample_current(s):
            if b.current_actual:
                b.live -= 1
            else:
                b.blank -= 1
            _advance_chamber(b)              # ход остаётся у актора
            out.append((prob, b))
        return out

    if item is Item.BURNER_PHONE:
        n = s.total()
        unknown_offsets = [off for off in range(1, n) if off not in s.actors[actor].phone]
        if not unknown_offsets:
            return [(1.0, s)]                # "how unfortunate"
        # значение каждого оффсета: если оппонент его знает (в ветке — правда),
        # оно фиксировано; иначе маргинал объединённого пула
        out = []
        w = 1.0 / len(unknown_offsets)
        for off in unknown_offsets:
            for pv, val in _offset_value_dist(s, actor, off):
                b = s.clone()
                b.actors[actor].phone[off] = val
                out.append((w * pv, b))
        return out

    raise ValueError(f"unhandled item {item}")


def apply_action(s0: GameState, action: Action) -> Branches:
    """Главная точка входа движка правил. Не мутирует s0."""
    s = s0.clone()
    actor = s.turn
    if action.kind is Act.SHOOT_OPP:
        return resolve_shot(s, at_self=False)
    if action.kind is Act.SHOOT_SELF:
        return resolve_shot(s, at_self=True)

    # USE
    if action.item is Item.ADRENALINE:
        s.actors[actor].items.remove(Item.ADRENALINE)
        s.actors[s.opp(actor)].items.remove(action.steal)
        return resolve_item(s, action.steal, actor)   # применяется немедленно
    s.actors[actor].items.remove(action.item)
    return resolve_item(s, action.item, actor)


# ============================ Легальные ходы ============================

def _item_usable(s: GameState, actor: int, item: Item) -> bool:
    """Можно ли ОСМЫСЛЕННО применить предмет прямо сейчас (фильтр и для
    собственной руки, и для цели адреналина)."""
    me, opp = s.actors[actor], s.actors[s.opp(actor)]
    ec = s.effective_current(actor)
    if item is Item.CIGARETTES:
        return me.hp < s.max_hp
    if item is Item.EXPIRED_MEDICINE:
        return me.hp < s.max_hp
    if item is Item.HANDSAW:
        return not s.saw_active
    if item is Item.HANDCUFFS:
        return (not opp.cuffed) and (not opp.just_uncuffed) and s.total() >= 2
    if item is Item.INVERTER:
        return True                       # теперь легален и на неизвестном
    if item is Item.MAGNIFYING_GLASS:
        return ec is None
    if item is Item.BEER:
        return s.total() >= 1
    if item is Item.BURNER_PHONE:
        return s.total() >= 2 and any(off not in me.phone for off in range(1, s.total()))
    if item is Item.ADRENALINE:
        return False                      # обрабатывается отдельно
    return False


def player_actions(s: GameState) -> List[Action]:
    acts: List[Action] = [SHOOT_OPP]
    me = s.actors[PLAYER]
    if s.effective_current(PLAYER) is not True:      # в известный live себе — бессмысленно
        acts.append(SHOOT_SELF)
    seen = set()
    for it in me.items:
        if it in seen:
            continue
        seen.add(it)
        if it is Item.ADRENALINE:
            steal_seen = set()
            for tgt in s.actors[DEALER].items:
                if tgt is Item.ADRENALINE or tgt in steal_seen:
                    continue
                steal_seen.add(tgt)
                # красть можно и «бесполезное» — чтобы сжечь и не оставить
                # дилеру (зеркальный denial); стоит ли — взвешивает поиск
                if _item_usable(s, PLAYER, tgt) or tgt in _DENIAL_ITEMS:
                    acts.append(Action(Act.USE, Item.ADRENALINE, tgt))
        elif _item_usable(s, PLAYER, it) or _denial_usable(s, it):
            acts.append(Action(Act.USE, it))
    return acts


# «Пустое» применение ради denial: сжечь предмет, чтобы дилер не украл его
# адреналином. Только предметы, чей холостой расход легален в игре и корректно
# обрабатывается resolve_item (сигареты капятся, телефон без неизвестных — no-op,
# лупа на известном детерминирована). Пила/наручники не входят: их повторное
# применение игра блокирует.
_DENIAL_ITEMS = (Item.CIGARETTES, Item.EXPIRED_MEDICINE,
                 Item.MAGNIFYING_GLASS, Item.BURNER_PHONE)


def _denial_usable(s: GameState, item: Item) -> bool:
    """Стоит ли рассматривать пустое применение предмета игроком. Единственный
    гейт — адреналин в руке дилера. НЕ проверяем полезность предмета дилеру по
    текущему состоянию: она может возникнуть внутри горизонта (пример: дилер
    фул хп сейчас, но твой же выстрел этим ходом его ранит — и сигареты станут
    целью кражи). Оценку «стоит ли жечь» отдаём поиску."""
    return item in _DENIAL_ITEMS and Item.ADRENALINE in s.actors[DEALER].items


def is_denial_use(s: GameState, a: Action) -> bool:
    """Является ли ход игрока denial-применением (для UI/логов): предмет
    (свой или украденный адреналином) применяется вхолостую, единственная
    ценность — увести его от оппонента."""
    if a.kind is not Act.USE:
        return False
    if a.item is Item.ADRENALINE:
        return not _item_usable(s, PLAYER, a.steal)
    return not _item_usable(s, PLAYER, a.item)


# ============================ Модель дилера (DoN) ============================

_DEALER_STEAL_PRIORITY = (Item.HANDCUFFS, Item.HANDSAW, Item.MAGNIFYING_GLASS,
                          Item.INVERTER, Item.CIGARETTES, Item.EXPIRED_MEDICINE,
                          Item.BURNER_PHONE, Item.BEER)


def dealer_policy(s: GameState) -> Action:
    """Приближение фиксированного AI дилера DoN. Читает ТОЛЬКО видимое дилеру:
    публичные счётчики/parity, свои знания, обе руки (предметы публичны), HP."""
    d = s.actors[DEALER]
    ec = s.effective_current(DEALER)

    def has(i: Item) -> bool:
        return i in d.items

    if d.hp < s.max_hp and has(Item.CIGARETTES):
        return Action(Act.USE, Item.CIGARETTES)
    if has(Item.BURNER_PHONE) and _item_usable(s, DEALER, Item.BURNER_PHONE):
        return Action(Act.USE, Item.BURNER_PHONE)
    if ec is None and has(Item.MAGNIFYING_GLASS) and s.total() > 1:
        return Action(Act.USE, Item.MAGNIFYING_GLASS)
    if has(Item.ADRENALINE):
        for tgt in _DEALER_STEAL_PRIORITY:
            if tgt in s.actors[PLAYER].items and _item_usable(s, DEALER, tgt):
                return Action(Act.USE, Item.ADRENALINE, tgt)
    # наручники — при любой возможности, пока есть боевые (наблюдаемое
    # поведение DoN: cuff перед известным live для чейна ход-в-ход)
    if has(Item.HANDCUFFS) and _item_usable(s, DEALER, Item.HANDCUFFS) and s.live > 0:
        return Action(Act.USE, Item.HANDCUFFS)
    if ec is True:
        if not s.saw_active and has(Item.HANDSAW):
            return Action(Act.USE, Item.HANDSAW)
        return SHOOT_OPP                                   # в игрока
    if ec is False:
        if has(Item.INVERTER):
            return Action(Act.USE, Item.INVERTER)          # blank -> live, затем в игрока
        return SHOOT_SELF
    # неизвестно
    p = s.p_live(DEALER)
    if p > 0.5:
        return SHOOT_OPP
    if p < 0.5:
        if has(Item.BEER):
            return Action(Act.USE, Item.BEER)
        return SHOOT_SELF
    return SHOOT_OPP                                       # 50/50 -> агрессивно


# ============================ Expectimax ============================

WIN, LOSS = 1000.0, -1000.0


def _leaf_eval(s: GameState) -> float:
    if s.actors[DEALER].hp <= 0:
        return WIN + _carry_score(s)
    if s.actors[PLAYER].hp <= 0:
        return LOSS
    v = (s.actors[PLAYER].hp - s.actors[DEALER].hp) * 10.0
    v += 1.0 if s.turn == PLAYER else -1.0
    # предметы на листе перезарядки: в раунде ими ещё играть + возможный
    # перенос; качественная оценка вместо плоского счёта
    v += 0.12 * (_hand_value(s.actors[PLAYER].items) - _hand_value(s.actors[DEALER].items))
    return v


# Ценность предмета для ПЕРЕНОСА в следующую игру (масштаб: пункты той же
# шкалы ±1000; заведомо меньше цены самой победы, сопоставимо с depth-бонусом,
# чтобы работать разменом «чуть медленнее/рискованнее победить, но сохранить
# пилу» только когда риск действительно мал).
_ITEM_CARRY = {
    Item.HANDSAW: 35.0, Item.HANDCUFFS: 35.0, Item.ADRENALINE: 30.0,
    Item.MAGNIFYING_GLASS: 25.0, Item.INVERTER: 25.0, Item.BURNER_PHONE: 20.0,
    Item.BEER: 15.0, Item.CIGARETTES: 15.0, Item.EXPIRED_MEDICINE: 8.0,
}


def _hand_value(items: List[Item]) -> float:
    return sum(_ITEM_CARRY[i] for i in items)


def _carry_score(s: GameState) -> float:
    """Бонус к победному терминалу: что мы уносим в следующую игру МИНУС что
    уносит дилер (его рука тоже переносится и играет против нас). Активен
    только если этот раунд — граница игр (carry=True)."""
    if not s.carry:
        return 0.0
    return _hand_value(s.actors[PLAYER].items) - _hand_value(s.actors[DEALER].items)


def _key(s: GameState) -> tuple:
    def actor_key(a: ActorState) -> tuple:
        return (a.hp, tuple(sorted(i.value for i in a.items)), a.cuffed,
                a.just_uncuffed, a.known_current, tuple(sorted(a.phone.items())),
                tuple(a.pending_phone))
    return (s.live, s.blank, s.turn, s.saw_active, s.invert_parity,
            s.current_actual, actor_key(s.actors[0]), actor_key(s.actors[1]))


def _dealer_private_visible(s: GameState) -> bool:
    """Есть ли в состоянии КОНКРЕТНЫЕ приватные знания дилера (значения его
    телефона, приватно известный ему текущий патрон). На узлах решения игрока
    такие ветки различимы, и голый argmax позволил бы поисковому «игроку»
    подглядывать. pending-домены не в счёт: они значение не раскрывают."""
    d = s.actors[DEALER]
    if d.phone:
        return True
    return d.known_current is not None and s.effective_current(PLAYER) is None


def _scrub_dealer_private(s: GameState) -> GameState:
    """«Взгляд игрока» на состояние: конкретные приватные знания дилера
    конвертируются обратно в pending-домены — факт знания сохранён (модель
    дилера остаётся информированной в ожидании), значение скрыто. Все ветки
    одного информационного множества затираются в одно состояние, поэтому
    селекционный подпоиск считается один раз и шарится через TT."""
    b = s.clone()
    d = b.actors[DEALER]
    if d.known_current is not None and b.effective_current(PLAYER) is None:
        d.pending_phone.append(((0,), 0))    # «знает текущий, значение скрыто»
        d.known_current = None
    for off in sorted(d.phone):
        d.pending_phone.append(((off,), 0))  # «знает этот оффсет, значение скрыто»
    d.phone = {}
    if b.current_actual is not None and b.effective_current(PLAYER) is None:
        b.current_actual = None              # актуал мог опираться на приватное
    return b


def _resolve_pending_phone(s: GameState) -> Branches:
    """Ленивое chance-разрешение реального дилерского reveal'a, не увиденного
    игроком. Оффсет равновероятен по ИСХОДНОМУ домену (протухшие слоты дают
    ветку «знания нет»); значение — по _offset_value_dist. Оффсет 0 = «reveal
    был про текущий патрон»: истина ветвится через sample_current (учитывает
    parity и правит счётчики), дилер получает known_current."""
    offs, dead = s.actors[DEALER].pending_phone[0]
    orig = len(offs) + dead
    base = s.clone()
    base.actors[DEALER].pending_phone = base.actors[DEALER].pending_phone[1:]
    out: Branches = []
    if dead:
        out.append((dead / orig, base.clone()))     # знание протухло
    w = 1.0 / orig
    for off in offs:
        if off == 0:
            for prob, b in sample_current(base.clone()):
                b.actors[DEALER].known_current = b.current_actual
                out.append((w * prob, b))
        else:
            for pv, val in _offset_value_dist(base, DEALER, off):
                b = base.clone()
                b.actors[DEALER].phone[off] = val
                out.append((w * pv, b))
    return out


def search(s: GameState, depth: int, _tt: dict) -> float:
    if s.actors[DEALER].hp <= 0:
        return WIN + depth + _carry_score(s)   # быстрые победы лучше; carry: что уносим
    if s.actors[PLAYER].hp <= 0:
        return LOSS - depth
    if depth <= 0 or s.total() == 0:
        return _leaf_eval(s)
    k = (_key(s), depth)
    if k in _tt:
        return _tt[k]
    if s.turn == DEALER and s.actors[DEALER].pending_phone:
        # разрешаем неувиденный reveal до узла решения дилера (не стоит ply)
        v = sum(prob * search(b, depth, _tt) for prob, b in _resolve_pending_phone(s))
        _tt[k] = v
        return v
    if s.turn == PLAYER:
        if _dealer_private_visible(s):
            # слепой argmax: ход ВЫБИРАЕТСЯ по взгляду игрока (приватные знания
            # дилера затёрты в pending — матожидание по информационному
            # множеству), а ОЦЕНИВАЕТСЯ выбранный ход по истинной ветке
            blind = _scrub_dealer_private(s)
            a_sel, v_sel = None, float("-inf")
            for a in player_actions(blind):
                av = _action_value(blind, a, depth, _tt)
                if av > v_sel:
                    a_sel, v_sel = a, av
            v = _action_value(s, a_sel, depth, _tt)
        else:
            v = max(_action_value(s, a, depth, _tt) for a in player_actions(s))
    else:
        v = _action_value(s, dealer_policy(s), depth, _tt)
    _tt[k] = v
    return v


def _action_value(s: GameState, a: Action, depth: int, _tt: dict) -> float:
    total = 0.0
    for prob, b in apply_action(s, a):
        total += prob * search(b, depth - 1, _tt)
    return total


def best_move(s: GameState, depth: int = 12) -> Tuple[Action, float]:
    """Лучший следующий ход игрока + его оценка. Предмет не завершает ход:
    применяй и вызывай снова, пока не получишь SHOOT_*."""
    assert s.turn == PLAYER, "не ход игрока"
    tt: dict = {}
    best, best_v = None, float("-inf")
    for a in player_actions(s):
        v = _action_value(s, a, depth, tt)
        if v > best_v:
            best, best_v = a, v
    return best, best_v


def ranked_moves(s: GameState, depth: int = 12) -> List[Tuple[Action, float]]:
    """Все легальные ходы игрока с оценками, отсортированные по убыванию
    (первый — лучший). Оценки считаются в общем transposition table, так что
    стоимость почти как у best_move."""
    assert s.turn == PLAYER, "не ход игрока"
    tt: dict = {}
    scored = [(a, _action_value(s, a, depth, tt)) for a in player_actions(s)]
    scored.sort(key=lambda av: av[1], reverse=True)
    return scored


def plan_turn(s: GameState, depth: int = 12, guard: int = 16) -> List[Action]:
    """Детерминированный план хода для известных/детерминированных действий.
    Останавливается на первом chance-действии или выстреле."""
    s = s.clone()
    out: List[Action] = []
    for _ in range(guard):
        a, _v = best_move(s, depth)
        out.append(a)
        if a.kind is not Act.USE:
            break
        branches = apply_action(s, a)
        if len(branches) != 1:
            break                       # дальше исход зависит от случайности
        s = branches[0][1]
    return out


# ============================ real_* хелперы ============================
# Для драйвинга РЕАЛЬНОЙ партии: ты наблюдаешь исходы и обновляешь состояние.

def real_use(s: GameState, actor: int, item: Item,
             observed=None, steal: Optional[Item] = None) -> GameState:
    """Наблюдаемое использование предмета актором `actor`. Ход НЕ завершается.
    Рука корректируется здесь же; для ADRENALINE передай steal — снимется
    adr у actor и steal у оппонента, затем украденное применится немедленно.

    Если предмета в модели не оказалось (рассинхрон), он молча считается
    бывшим в руке: наблюдение реальности важнее модели.

    observed по типу применяемого предмета:
      MAGNIFYING_GLASS  bool | None      что показала лупа; None = приватный
                                         reveal оппонента, belief не трогаем
      BEER              bool             выброшенный патрон был live?
      BURNER_PHONE      (shell_no, bool) | None
                                         номер патрона В НУМЕРАЦИИ ИГРЫ
                                         (текущий = №1, телефон называет 2..N)
                                         и live?; None = чужой телефон
      EXPIRED_MEDICINE  bool             сработали (+2)? иначе -1
      остальные         None             детерминированный публичный эффект
    """
    s = s.clone()
    if item is Item.ADRENALINE:
        if steal is None:
            raise ValueError("для ADRENALINE укажи steal")
        _remove_from_hand(s, actor, Item.ADRENALINE)
        _remove_from_hand(s, s.opp(actor), steal)
        item = steal
    else:
        _remove_from_hand(s, actor, item)

    if item is Item.MAGNIFYING_GLASS:
        if observed is not None:
            if s.current_actual is None:
                _materialize(s, original_is_live=(observed ^ (s.invert_parity % 2 == 1)))
            s.actors[actor].known_current = observed
        return s

    if item is Item.BEER:
        if observed is None:
            raise ValueError("пиво публично: нужен выброшенный патрон (live/blank)")
        if s.current_actual is None:
            _materialize(s, original_is_live=(observed ^ (s.invert_parity % 2 == 1)))
        if observed:
            s.live -= 1
        else:
            s.blank -= 1
        _advance_chamber(s)                  # ход остаётся у актора
        return s

    if item is Item.BURNER_PHONE:
        if observed is None:
            # чужой (дилерский) телефон: reveal приватен. Фиксируем ФАКТ знания:
            # один из оффсетов 1..n-1 теперь известен актору. Разрешится
            # ленивым chance-узлом в поиске (_resolve_pending_phone).
            if s.total() >= 2:
                s.actors[actor].pending_phone.append(
                    (tuple(range(1, s.total())), 0))
            return s
        shell_no, is_live = observed
        if not (2 <= shell_no <= s.total()):
            raise ValueError(f"номер патрона: 2..{s.total()} (текущий = №1)")
        s.actors[actor].phone[shell_no - 1] = is_live   # нумерация игры -> оффсет
        return s

    if item is Item.EXPIRED_MEDICINE:
        if observed is None:
            raise ValueError("таблетки публичны: нужен исход (сработали или нет)")
        a = s.actors[actor]
        a.hp = min(s.max_hp, a.hp + 2) if observed else a.hp - 1
        return s

    # cig / saw / cuff / inv — детерминированный публичный эффект;
    # resolve_item руку не трогает (уже снята выше)
    return resolve_item(s, item, actor)[0][1]


def _remove_from_hand(s: GameState, actor: int, item: Item) -> None:
    hand = s.actors[actor].items
    if item in hand:
        hand.remove(item)


def real_reload(s: GameState, live: int, blank: int,
                new_player_items: List[Item] = (),
                new_dealer_items: List[Item] = (),
                player_first: bool = True) -> GameState:
    """Новый раунд: перезаряженная труба, сброс эффектов стола (пила, parity,
    наручники, приватные знания), раздача новых предметов, чей ход."""
    s = s.clone()
    s.live, s.blank = live, blank
    s.saw_active = False
    s.invert_parity = 0
    s.current_actual = None
    for a in s.actors:
        a.known_current = None
        a.phone.clear()
        a.pending_phone = []
        a.cuffed = False          # наручники снимаются при перезарядке
        a.just_uncuffed = False   # анти-чейн не переносится через раунд
    s.actors[PLAYER].items = list(new_player_items)
    s.actors[DEALER].items = list(new_dealer_items)
    s.turn = PLAYER if player_first else DEALER
    return s


def real_use_deterministic(s: GameState, action: Action) -> GameState:
    """Legacy-обёртка: детерминированный предмет от лица s.turn."""
    return real_use(s, s.turn, action.item, steal=action.steal)


def real_shot(s: GameState, at_self: bool, was_live: bool) -> GameState:
    s = s.clone()
    actor = s.turn
    # фиксируем наблюдённую истину
    par_odd = s.invert_parity % 2 == 1
    if s.current_actual is None:
        _materialize(s, original_is_live=(was_live ^ par_odd))
    dmg = s.shot_damage()
    s.saw_active = False
    if was_live:
        s.live -= 1
        victim = actor if at_self else s.opp(actor)
        s.actors[victim].hp -= dmg
    else:
        s.blank -= 1
    _advance_chamber(s)
    _end_shot_turn(s, actor, blank_into_self=(not was_live and at_self))
    return s


# ============================ Демо / регрессия ============================

def st(live: int, blank: int, php: int, dhp: int, max_hp: int,
       pitems: List[Item] = (), ditems: List[Item] = (),
       player_knows: Optional[bool] = None, carry: bool = False) -> GameState:
    g = GameState(live, blank, max_hp,
                  [ActorState(php, list(pitems)), ActorState(dhp, list(ditems))])
    g.carry = carry
    if player_knows is not None:
        g.actors[PLAYER].known_current = player_knows
        g.current_actual = player_knows
    return g


def _demo() -> None:
    def show(name: str, g: GameState, depth: int = 12) -> Action:
        a, v = best_move(g, depth)
        print(f"{name:<52} -> {str(a):<38} (eval {v:+.1f}, p_live={g.p_live(PLAYER):.2f})")
        return a

    print("=== Регрессия бага инвертора (счётчики) ===")
    g = st(1, 3, 3, 3, 4, pitems=[Item.INVERTER], player_knows=False)
    g2 = real_use_deterministic(g, Action(Act.USE, Item.INVERTER))
    assert (g2.live, g2.blank) == (2, 2), (g2.live, g2.blank)
    g3 = real_shot(g2, at_self=False, was_live=True)
    assert (g3.live, g3.blank) == (1, 2), (g3.live, g3.blank)   # раньше было бы 0/3
    print(f"1L/3B, known blank -> invert -> fire live: остаток {g3.live}L/{g3.blank}B  OK\n")

    print("=== Ключевые сценарии ===")
    a = show("sure live, dealer 1 HP", st(2, 2, 3, 1, 4, player_knows=True))
    assert a == SHOOT_OPP

    a = show("sure blank + inverter + saw, dealer 2 HP",
             st(1, 3, 3, 2, 4, pitems=[Item.INVERTER, Item.HANDSAW], player_knows=False))
    assert a.item is Item.INVERTER or a.item is Item.HANDSAW

    a = show("НОВОЕ: unknown p=0.25, есть инвертор",
             st(1, 3, 4, 3, 4, pitems=[Item.INVERTER]))
    a = show("НОВОЕ: unknown p=0.25 @1HP, есть пиво (vs self-shot)",
             st(1, 3, 1, 3, 4, pitems=[Item.BEER]))
    a = show("НОВОЕ: p=0.75, dealer 2 HP, пила на вероятном live",
             st(3, 1, 4, 2, 4, pitems=[Item.HANDSAW]))
    show("p=0.25, без предметов", st(1, 3, 4, 3, 4))
    show("p=0.75, без предметов", st(3, 1, 4, 3, 4))
    show("50/50, оба 2/2 HP, у ДИЛЕРА пила", st(1, 1, 2, 2, 2, ditems=[Item.HANDSAW]))
    show("50/50 @1HP", st(1, 1, 1, 3, 4))
    a = show("телефон: 3 патрона, offset1 известен live, есть пиво",
             _phone_demo_state())
    show("адреналин: у дилера inverter+saw, шара 50/50",
         st(2, 2, 4, 3, 4, pitems=[Item.ADRENALINE], ditems=[Item.INVERTER, Item.HANDSAW]))

    print("\n=== Анти-чейн наручников ===")
    g = st(2, 2, 4, 4, 4, pitems=[Item.HANDCUFFS, Item.HANDCUFFS])
    g = real_use_deterministic(g, Action(Act.USE, Item.HANDCUFFS))
    g = real_shot(g, at_self=False, was_live=True)     # дилер скипает, ход снова наш
    assert g.turn == PLAYER and g.actors[DEALER].just_uncuffed
    acts = player_actions(g)
    assert not any(x.item is Item.HANDCUFFS for x in acts), "чейн наручников должен быть запрещён"
    print("cuff -> shot -> skip: повторный cuff недоступен  OK")

    print("\n=== План хода (детерминированная часть) ===")
    g = st(1, 3, 3, 2, 4, pitems=[Item.INVERTER, Item.HANDSAW], player_knows=False)
    for i, a in enumerate(plan_turn(g), 1):
        print(f"   {i}. {a}")


def _phone_demo_state() -> GameState:
    g = st(2, 1, 3, 3, 4, pitems=[Item.BEER])
    g.actors[PLAYER].phone[1] = True     # следующий после текущего — live
    return g


if __name__ == "__main__":
    _demo()
