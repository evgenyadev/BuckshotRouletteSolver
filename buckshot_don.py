"""
Buckshot Roulette — Double or Nothing solver (full rewrite).

Architecture
------------
ActorState  — abstraction of a participant (player / dealer). EACH has their own
              private knowledge: known_current (result of THEIR OWN magnifying
              glass) and phone (results of THEIR OWN phone, offset -> is_live).
              HP, items, handcuffs.
GameState   — shared (public) part: live/blank counters in the shell tube (both
              players see them and update them identically), inverter parity on
              the current shell, saw, whose turn.
              current_actual — internal search-only field: the "sampled" truth
              of the current shell inside a chance-node branch. Actor policies
              do NOT read it (that would leak information); only the resolver
              reads it.

Layers
------
1) apply_action(state, action) -> [(prob, new_state)]
   The honest rules engine. All random events (shooting an unknown shell,
   magnifying glass, beer, phone, expired medicine) are chance-nodes with
   branching.
2) dealer_policy(state) — deterministic model of the DoN dealer AI (an
   approximation of the decompiled AI). Reads only what the dealer actually sees.
3) search(state, depth) — expectimax exploiting the fixed dealer policy (not
   worst-case). Transposition cache keyed by a canonical key.
4) best_move(state, depth) — public API: best NEXT move.
   Items don't end the turn: apply to the real state (real_* helpers) and call
   again until you get a SHOOT_*.

Gaps fixed vs. the Java version
--------------------------------
* The inverter now corrects the live/blank counters at the moment of the flip
  (previously it corrupted the posterior of the whole tube after a shot).
* The inverter is allowed on an UNKNOWN shell (invert_parity: p -> 1-p); on
  firing, the opposite counter is decremented.
* Magnifying glass/beer/phone/medicine are true chance-nodes in the search.
* Phone: offsets shift after a shot/beer, offset 1 gets promoted to the known
  current shell (beer+phone synergy works).
* Handcuffs: anti-chain (can't be reapplied until the opponent has played a
  full turn) via just_uncuffed.
* Adrenaline: the stolen item is applied IMMEDIATELY (a composite action); the
  steal target is filtered by usability in the current state.
* Beer is available to the search as an alternative to a self-shot (strictly
  safer when p<0.5); the saw is considered even on a probable live, not only a
  guaranteed one.
* Knowledge is asymmetric: the dealer's magnifying glass makes the shell known
  to the DEALER, but not to the player (in the search — branching by the
  player's belief, inside the branch the dealer "knows").

Dealer's phone (modeled)
-------------------------
* IN THE SEARCH: dealer_policy uses the phone; the reveal is a chance-node
  over the joint pool (see below), the knowledge is stored in dealer.phone and
  then exploited by the policy via effective_current/p_live(DEALER).
* IN THE REAL GAME: the player doesn't see what the dealer's phone showed.
  real_use records the FACT of the knowledge as pending_phone = (possible
  offsets, expired slots). Offsets shift together with the tube
  (_advance_chamber); a slot that reaches the current shell (0) and leaves the
  tube expires. Resolution happens via a lazy chance-node in search() at the
  first dealer decision node.
* Probability consistency: once a branch contains the dealer's private truth
  about future shells, weighting the current shell by the PLAYER's belief is
  no longer valid (it would create contradictory branches). sample_current and
  reveals are weighted by the JOINT POOL (_joint_pool): counters minus all
  knowledge recorded by both sides. As long as the dealer has no private
  knowledge, the joint pool is identical to the player's pool — previous
  behavior is preserved.

Known limitations (deliberate)
-------------------------------
* Round reload (shells==0) is not expanded further — it's a leaf evaluated by HP.
* dealer_policy is an approximation; the real DoN dealer is subtler in places.
* The real dealer's behavior is not used for Bayesian inference about their
  knowledge (e.g., a confident self-shot doesn't raise the belief that they
  knew it was a blank).
* Leakage of the dealer's private knowledge into the player's decision nodes is
  closed via a "blind argmax": when the dealer has concrete private knowledge,
  the player's move is CHOSEN using the scrubbed state (knowledge -> pending,
  i.e. expectation over the information set), but EVALUATED on the true
  branch. Branches within one information set are scrubbed into a single
  state and share the selection sub-search via the TT. Remaining
  approximations: pending weights aren't updated based on dealer behavior; the
  rare corner of parity + materialization after the opponent's magnifying
  glass is scrubbed crudely (the actual is reset without restoring parity).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

# ============================ Base types ============================

class Item(Enum):
    MAGNIFYING_GLASS = auto()   # reveal the current shell (private)
    CIGARETTES = auto()         # +1 HP (capped at maxHp)
    BEER = auto()               # eject the current shell (publicly visible which), turn doesn't end
    HANDSAW = auto()            # next shot = 2 damage
    HANDCUFFS = auto()          # opponent skips a turn (anti-chain)
    INVERTER = auto()           # flip the current shell live<->blank
    ADRENALINE = auto()         # steal an opponent's item and apply it IMMEDIATELY
    BURNER_PHONE = auto()       # reveal a random NON-current shell (private)
    EXPIRED_MEDICINE = auto()   # 50%: +2 HP, 50%: -1 HP


class Act(Enum):
    SHOOT_SELF = auto()
    SHOOT_OPP = auto()
    USE = auto()


@dataclass(frozen=True)
class Action:
    kind: Act
    item: Optional[Item] = None
    steal: Optional[Item] = None   # for ADRENALINE: what to steal (and apply immediately)

    def __str__(self) -> str:
        if self.kind is Act.USE:
            if self.item is Item.ADRENALINE:
                return f"USE ADRENALINE -> steal+use {self.steal.name}"
            return f"USE {self.item.name}"
        return "SHOOT_OPPONENT" if self.kind is Act.SHOOT_OPP else "SHOOT_SELF"


SHOOT_SELF = Action(Act.SHOOT_SELF)
SHOOT_OPP = Action(Act.SHOOT_OPP)


PLAYER, DEALER = 0, 1

# ============================ State ============================

@dataclass
class ActorState:
    hp: int
    items: List[Item] = field(default_factory=list)
    cuffed: bool = False           # will skip their next turn
    just_uncuffed: bool = False    # just served handcuffs -> can't be cuffed again immediately
    known_current: Optional[bool] = None          # private knowledge of the current shell
    phone: Dict[int, bool] = field(default_factory=dict)  # offset>=1 -> is_live (private)
    # Unresolved reveals of OWN phone, not observable by the opponent
    # (real dealer): list of (possible offsets, number of expired slots).
    # Offset 0 = "the reveal could have been about the current shell" (slot reached the muzzle).
    pending_phone: List[Tuple[Tuple[int, ...], int]] = field(default_factory=list)

    def clone(self) -> "ActorState":
        a = ActorState(self.hp, list(self.items), self.cuffed, self.just_uncuffed,
                       self.known_current, dict(self.phone), list(self.pending_phone))
        return a


@dataclass
class GameState:
    live: int                      # public counter of live shells in the tube (incl. current)
    blank: int                     # public counter of blanks
    max_hp: int
    actors: List[ActorState]
    turn: int = PLAYER
    saw_active: bool = False
    invert_parity: int = 0         # number of unresolved flips of the current UNKNOWN shell (mod 2)
    current_actual: Optional[bool] = None  # search-internal field (truth inside the branch)
    carry: bool = False            # items carry over to the next game on a win
                                   # (GAME boundary: winning 3rd round; within a game — False)

    # -------- utilities --------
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

    # -------- belief / knowledge --------
    def pool(self, who: int) -> Tuple[int, int]:
        """(live, blank) among shells unknown to actor `who` INDIVIDUALLY
        (the current shell is drawn from this pool)."""
        fl = sum(1 for v in self.actors[who].phone.values() if v)
        fb = sum(1 for v in self.actors[who].phone.values() if not v)
        return max(0, self.live - fl), max(0, self.blank - fb)

    def effective_current(self, who: int) -> Optional[bool]:
        """What actor `who` knows about the current shell: direct knowledge or
        deduction from their own pool. Accounts for inverter parity (the
        inverter is public)."""
        k = self.actors[who].known_current
        if k is not None:
            return k  # knowledge is stored AFTER flips already applied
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
        """Subjective probability that 'the current shell is live' for actor who."""
        ec = self.effective_current(who)
        if ec is not None:
            return 1.0 if ec else 0.0
        pl, pb = self.pool(who)
        tot = pl + pb
        if tot == 0:
            return 0.0
        p = pl / tot
        return 1.0 - p if self.invert_parity % 2 == 1 else p


# ============================ Rules resolver ============================
# All functions receive a state that can be mutated (clone it outside), and
# return a list of (prob, state) — chance-branching.

Branches = List[Tuple[float, GameState]]


def _known_truth(s: GameState) -> Optional[bool]:
    """The truth of the current shell, if already fixed by anything: a search
    sample or someone's reliable knowledge/deduction."""
    if s.current_actual is not None:
        return s.current_actual
    for who in (PLAYER, DEALER):
        ec = s.effective_current(who)
        if ec is not None:
            return ec
    return None


def _joint_pool(s: GameState) -> Tuple[int, int]:
    """(live, blank) among shells not fixed by ANYONE's knowledge: counters
    minus the union of both sides' phones minus the known current shell. This
    is the objective distribution inside a search branch where all recorded
    knowledge is true. Without the dealer's private knowledge this matches the
    player's pool."""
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
        # counters are physical: subtract the ORIGINAL type of the current shell (pre-flip)
        orig = t ^ (s.invert_parity % 2 == 1)
        if orig:
            pl = max(0, pl - 1)
        else:
            pb = max(0, pb - 1)
    return pl, pb


def _offset_value_dist(s: GameState, actor: int, off: int) -> Tuple[Tuple[float, bool], ...]:
    """Distribution of the shell value at offset `off`, unknown to `actor`.
    If the opponent knows it (true within this branch) — the value is fixed,
    otherwise — the marginal of the joint pool."""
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
    """Fix the truth of the current shell. `original` is the type BEFORE
    parity flips. If parity is odd, the shell was physically converted: fix
    the counters."""
    actual = original_is_live ^ (s.invert_parity % 2 == 1)
    if s.invert_parity % 2 == 1:
        if actual:      # was blank, became live
            s.blank -= 1
            s.live += 1
        else:           # was live, became blank
            s.live -= 1
            s.blank += 1
    s.invert_parity = 0
    s.current_actual = actual


def sample_current(s: GameState) -> Branches:
    """Branch on the truth of the current shell. Weights — by the joint pool:
    inside a branch all recorded knowledge (including the dealer's private
    knowledge) is true, and the truth of the current shell must be consistent
    with it. As long as the dealer has no private knowledge, this is identical
    to the player's belief (previous behavior).
    Returns states with current_actual != None."""
    t = _known_truth(s)
    if t is not None:
        if s.current_actual is None:
            # knowledge exists but actual isn't fixed yet; parity may have
            # meant a physical conversion — materialize correctly (fixes counters)
            _materialize(s, original_is_live=(t ^ (s.invert_parity % 2 == 1)))
        return [(1.0, s)]
    pl, pb = _joint_pool(s)
    tot = pl + pb
    p = (pl / tot) if tot else 0.0
    if s.invert_parity % 2 == 1:
        p = 1.0 - p                           # parity: flip the belief of the current shell
    out: Branches = []
    par_odd = s.invert_parity % 2 == 1
    if p > 0.0:
        b = s.clone()
        _materialize(b, original_is_live=(True ^ par_odd))   # original such that actual=live
        out.append((p, b))
    if p < 1.0:
        b = s.clone()
        _materialize(b, original_is_live=(False ^ par_odd))
        out.append((1.0 - p, b))
    return out


def _advance_chamber(s: GameState) -> None:
    """The current shell has left the tube (shot/beer): shift phone offsets,
    promote offset 1 to known_current, reset parity/actual."""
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
            promoted_truth = promo          # the phone tells the truth
        if a.pending_phone:
            new_pend: List[Tuple[Tuple[int, ...], int]] = []
            for offs, dead in a.pending_phone:
                shifted: List[int] = []
                d = dead
                for off in offs:
                    if off == 0:
                        d += 1              # the reveal was about the shell that left — expired
                    else:
                        shifted.append(off - 1)   # 1 -> 0: could be about the NEW current shell
                if shifted:
                    new_pend.append((tuple(shifted), d))
                # no slots left -> knowledge fully expired, drop the domain
            a.pending_phone = new_pend
    if promoted_truth is not None:
        s.current_actual = promoted_truth


def _end_shot_turn(s: GameState, actor: int, blank_into_self: bool) -> None:
    """Pass the turn after a shot (the only thing that ends a turn)."""
    if blank_into_self:
        s.turn = actor                       # blank into self -> turn stays
        return
    s.actors[actor].just_uncuffed = False    # the actor has played a full turn
    o = s.opp(actor)
    if s.actors[o].cuffed:
        s.actors[o].cuffed = False
        s.actors[o].just_uncuffed = True
        s.turn = actor                       # opponent is skipped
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
    """Apply an item (turn does NOT end). The item must already have been
    removed from the hand by the caller (for adrenaline — from the opponent's
    hand)."""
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
            s.invert_parity ^= 1             # flip the belief: p -> 1-p
            return [(1.0, s)]
        # whoever knew the shell BEFORE the flip (directly or by deduction) knows it after too:
        pre_eff = [s.effective_current(PLAYER), s.effective_current(DEALER)]
        if s.current_actual is None:         # fix the truth (fixes counters under parity)
            _materialize(s, original_is_live=(t ^ (s.invert_parity % 2 == 1)))
        # physical flip: counters + actual + knowledge
        if s.current_actual:
            s.live -= 1
            s.blank += 1
        else:
            s.blank -= 1
            s.live += 1
        s.current_actual = not s.current_actual
        for who in (PLAYER, DEALER):
            if pre_eff[who] is not None:
                s.actors[who].known_current = not pre_eff[who]   # the flip is public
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
            _advance_chamber(b)              # turn stays with the actor
            out.append((prob, b))
        return out

    if item is Item.BURNER_PHONE:
        n = s.total()
        unknown_offsets = [off for off in range(1, n) if off not in s.actors[actor].phone]
        if not unknown_offsets:
            return [(1.0, s)]                # "how unfortunate"
        # value of each offset: if the opponent knows it (true within this
        # branch), it's fixed; otherwise — the marginal of the joint pool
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
    """Main entry point of the rules engine. Does not mutate s0."""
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
        return resolve_item(s, action.steal, actor)   # applied immediately
    s.actors[actor].items.remove(action.item)
    return resolve_item(s, action.item, actor)


# ============================ Legal moves ============================

def _item_usable(s: GameState, actor: int, item: Item) -> bool:
    """Can the item be MEANINGFULLY applied right now (filter for both the
    actor's own hand and the adrenaline steal target)."""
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
        return True
    if item is Item.MAGNIFYING_GLASS:
        return ec is None
    if item is Item.BEER:
        return s.total() >= 1
    if item is Item.BURNER_PHONE:
        return s.total() >= 2 and any(off not in me.phone for off in range(1, s.total()))
    if item is Item.ADRENALINE:
        return False                      # handled separately
    return False


def player_actions(s: GameState) -> List[Action]:
    acts: List[Action] = [SHOOT_OPP]
    me = s.actors[PLAYER]
    if s.effective_current(PLAYER) is not True:      # shooting yourself on a known live is pointless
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
                # stealing "useless" items is also allowed — to burn them and
                # deny the dealer (mirror denial); whether it's worth it is
                # weighed by the search
                if _item_usable(s, PLAYER, tgt) or tgt in _DENIAL_ITEMS:
                    acts.append(Action(Act.USE, Item.ADRENALINE, tgt))
        elif _item_usable(s, PLAYER, it) or _denial_usable(s, it):
            acts.append(Action(Act.USE, it))
    return acts


# "Empty" use for denial's sake: burn an item so the dealer can't steal it via
# adrenaline. Only items whose no-op use is legal in the game and handled
# correctly by resolve_item (cigarettes cap out, phone with no unknowns is a
# no-op, magnifying glass on a known shell is deterministic). Saw/handcuffs
# aren't included: the game blocks reapplying them.
_DENIAL_ITEMS = (Item.CIGARETTES, Item.EXPIRED_MEDICINE,
                 Item.MAGNIFYING_GLASS, Item.BURNER_PHONE)


def _denial_usable(s: GameState, item: Item) -> bool:
    """Is it worth considering an empty use of the item by the player? The
    only gate is adrenaline in the dealer's hand. We do NOT check the item's
    usefulness to the dealer in the current state: it may arise within the
    horizon (e.g., the dealer is at full HP right now, but this very shot of
    ours may wound them this turn — and cigarettes would become a steal
    target). Whether it's "worth burning" is left to the search."""
    return item in _DENIAL_ITEMS and Item.ADRENALINE in s.actors[DEALER].items


def is_denial_use(s: GameState, a: Action) -> bool:
    """Is the player's move a denial use (for UI/logs): an item (own or stolen
    via adrenaline) is applied with no real effect, the only value being to
    take it away from the opponent."""
    if a.kind is not Act.USE:
        return False
    if a.item is Item.ADRENALINE:
        return not _item_usable(s, PLAYER, a.steal)
    return not _item_usable(s, PLAYER, a.item)


# ============================ Dealer model (DoN) ============================

def dealer_policy_dist(s: GameState) -> List[Tuple[float, Action]]:
    """Approximation of the fixed DoN dealer AI as a DISTRIBUTION over actions.
    Reads ONLY what the dealer actually sees: public counters/parity, their own
    knowledge, both hands (items are public), HP.

    Adrenaline model: the dealer plays its OWN items first and
    steals only what its current line still wants, never greedily

    Known model noise (deliberately not fixed): the mutual order of
    glass/cigarettes/phone/handcuffs varies between observations
    (g→c→p vs p→g, h→g vs g→h). These
    items don't interact, so any fixed order is outcome-equivalent; we keep
    the canonical one below."""
    d = s.actors[DEALER]
    ec = s.effective_current(DEALER)

    def has(i: Item) -> bool:
        return i in d.items

    def steal(i: Item) -> Optional[Action]:
        """Steal+use `i` if the dealer holds adrenaline, the player holds `i`,
        and the dealer doesn't have its own copy (own items are always
        preferred and were checked earlier)."""
        if has(Item.ADRENALINE) and i in s.actors[PLAYER].items and not has(i):
            return Action(Act.USE, Item.ADRENALINE, i)
        return None

    def one(a: Action) -> List[Tuple[float, Action]]:
        return [(1.0, a)]

    phone_usable = has(Item.BURNER_PHONE) and _item_usable(s, DEALER, Item.BURNER_PHONE)
    beer_wanted = ec is None and not phone_usable

    # ---- heal (own cigarettes first; medicine only when -1 can't kill) ----
    if d.hp < s.max_hp and has(Item.CIGARETTES):
        return one(Action(Act.USE, Item.CIGARETTES))
    if s.max_hp > d.hp >= 2 and has(Item.EXPIRED_MEDICINE):
        return one(Action(Act.USE, Item.EXPIRED_MEDICINE))
    # ---- own info / control items ----
    if phone_usable:
        return one(Action(Act.USE, Item.BURNER_PHONE))
    if has(Item.HANDCUFFS) and _item_usable(s, DEALER, Item.HANDCUFFS) and s.live > 0:
        return one(Action(Act.USE, Item.HANDCUFFS))
    if beer_wanted and has(Item.BEER):
        return one(Action(Act.USE, Item.BEER))
    if ec is None and has(Item.MAGNIFYING_GLASS) and s.total() > 1:
        return one(Action(Act.USE, Item.MAGNIFYING_GLASS))
    # ---- adrenaline: steal what the line wants, in the line's own order ----
    if d.hp < s.max_hp and (a := steal(Item.CIGARETTES)):
        return one(a)
    if s.max_hp > d.hp >= 2 and (a := steal(Item.EXPIRED_MEDICINE)):
        return one(a)
    if s.total() >= 2 and (a := steal(Item.BURNER_PHONE)):
        return one(a)
    if _item_usable(s, DEALER, Item.HANDCUFFS) and s.live > 0 and (a := steal(Item.HANDCUFFS)):
        return one(a)
    if ec is None and s.total() > 1 and (a := steal(Item.MAGNIFYING_GLASS)):
        return one(a)
    if beer_wanted and (a := steal(Item.BEER)):
        return one(a)
    # ---- resolution ----
    if ec is True:
        if not s.saw_active:
            if has(Item.HANDSAW):
                return one(Action(Act.USE, Item.HANDSAW))
            if (a := steal(Item.HANDSAW)):
                return one(a)
        return one(SHOOT_OPP)                              # at the player
    if ec is False:
        if has(Item.INVERTER):
            return one(Action(Act.USE, Item.INVERTER))     # blank -> live, then at the player
        if (a := steal(Item.INVERTER)):
            return one(a)
        return one(SHOOT_SELF)
    # unknown
    p = s.p_live(DEALER)
    if p > 0.5:
        if p >= 0.7 and not s.saw_active:
            if has(Item.HANDSAW):
                return one(Action(Act.USE, Item.HANDSAW))
            if (a := steal(Item.HANDSAW)):
                return one(a)
        return one(SHOOT_OPP)
    if p < 0.5:
        return one(SHOOT_SELF)
    # exactly 50/50 -> coin flip (see docstring)
    return [(0.5, SHOOT_OPP), (0.5, SHOOT_SELF)]


def dealer_policy(s: GameState) -> Action:
    """Deterministic view of dealer_policy_dist (mode of the distribution;
    at the 50/50 coin flip returns SHOOT_OPP). Kept for UI/prediction; the
    search averages over the full distribution."""
    return dealer_policy_dist(s)[0][1]


# ============================ Expectimax ============================

WIN, LOSS = 1000.0, -1000.0


def _leaf_eval(s: GameState) -> float:
    if s.actors[DEALER].hp <= 0:
        return WIN + _carry_score(s)
    if s.actors[PLAYER].hp <= 0:
        return LOSS
    v = (s.actors[PLAYER].hp - s.actors[DEALER].hp) * 10.0
    v += 1.0 if s.turn == PLAYER else -1.0
    # items at a reload leaf: they'll still be played this round + possible
    # carry-over; a qualitative estimate instead of a flat count
    v += 0.12 * (_hand_value(s.actors[PLAYER].items) - _hand_value(s.actors[DEALER].items))
    return v


# Item value for CARRY-OVER into the next game (scale: points on the same
# ±1000 scale; deliberately smaller than the value of winning itself,
# comparable to the depth bonus, so it trades off "win slightly slower/riskier
# but keep the saw" only when the risk is genuinely small).
_ITEM_CARRY = {
    Item.HANDSAW: 35.0, Item.HANDCUFFS: 35.0, Item.ADRENALINE: 30.0,
    Item.MAGNIFYING_GLASS: 25.0, Item.INVERTER: 25.0, Item.BURNER_PHONE: 20.0,
    Item.BEER: 15.0, Item.CIGARETTES: 15.0, Item.EXPIRED_MEDICINE: 8.0,
}


def _hand_value(items: List[Item]) -> float:
    return sum(_ITEM_CARRY[i] for i in items)


def _carry_score(s: GameState) -> float:
    """Bonus added to the winning terminal: what we carry into the next game
    MINUS what the dealer carries (their hand also carries over and plays
    against us). Active only if this round is a game boundary (carry=True)."""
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
    """Is there any CONCRETE private dealer knowledge in the state (values of
    their phone, a privately known current shell)? At the player's decision
    nodes such branches are distinguishable, and a bare argmax would let the
    searching "player" peek. pending-domains don't count: they don't reveal a
    value."""
    d = s.actors[DEALER]
    if d.phone:
        return True
    return d.known_current is not None and s.effective_current(PLAYER) is None


def _scrub_dealer_private(s: GameState) -> GameState:
    """The "player's view" of the state: concrete private dealer knowledge is
    converted back into pending-domains — the fact of knowing is preserved
    (the dealer model stays informed in expectation), the value is hidden. All
    branches of one information set are scrubbed into a single state, so the
    selection sub-search is computed once and shared via the TT."""
    b = s.clone()
    d = b.actors[DEALER]
    if d.known_current is not None and b.effective_current(PLAYER) is None:
        d.pending_phone.append(((0,), 0))    # "knows the current shell, value hidden"
        d.known_current = None
    for off in sorted(d.phone):
        d.pending_phone.append(((off,), 0))  # "knows this offset, value hidden"
    d.phone = {}
    if b.current_actual is not None and b.effective_current(PLAYER) is None:
        b.current_actual = None              # the actual may have relied on private info
    return b


def _resolve_pending_phone(s: GameState) -> Branches:
    """Lazy chance-resolution of a real dealer reveal not seen by the player.
    The offset is equiprobable over the ORIGINAL domain (expired slots produce
    a "no knowledge" branch); the value comes from _offset_value_dist. Offset 0
    = "the reveal was about the current shell": the truth branches via
    sample_current (accounts for parity and fixes counters), the dealer gets
    known_current."""
    offs, dead = s.actors[DEALER].pending_phone[0]
    orig = len(offs) + dead
    base = s.clone()
    base.actors[DEALER].pending_phone = base.actors[DEALER].pending_phone[1:]
    out: Branches = []
    if dead:
        out.append((dead / orig, base.clone()))     # knowledge expired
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
        return WIN + depth + _carry_score(s)   # faster wins are better; carry: what we take with us
    if s.actors[PLAYER].hp <= 0:
        return LOSS - depth
    if depth <= 0 or s.total() == 0:
        return _leaf_eval(s)
    k = (_key(s), depth)
    if k in _tt:
        return _tt[k]
    if s.turn == DEALER and s.actors[DEALER].pending_phone:
        # resolve an unseen reveal before the dealer's decision node (doesn't cost a ply)
        v = sum(prob * search(b, depth, _tt) for prob, b in _resolve_pending_phone(s))
        _tt[k] = v
        return v
    if s.turn == PLAYER:
        if _dealer_private_visible(s):
            # blind argmax: the move is CHOSEN from the player's view (the
            # dealer's private knowledge is scrubbed into pending — an
            # expectation over the information set), but the chosen move is
            # EVALUATED on the true branch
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
        v = sum(pa * _action_value(s, a, depth, _tt)
                for pa, a in dealer_policy_dist(s))
    _tt[k] = v
    return v


def _action_value(s: GameState, a: Action, depth: int, _tt: dict) -> float:
    total = 0.0
    for prob, b in apply_action(s, a):
        total += prob * search(b, depth - 1, _tt)
    return total


def best_move(s: GameState, depth: int = 12) -> Tuple[Action, float]:
    """Best next player move + its evaluation. An item doesn't end the turn:
    apply it and call again until you get a SHOOT_*."""
    assert s.turn == PLAYER, "not the player's turn"
    tt: dict = {}
    best, best_v = None, float("-inf")
    for a in player_actions(s):
        v = _action_value(s, a, depth, tt)
        if v > best_v:
            best, best_v = a, v
    return best, best_v


def ranked_moves(s: GameState, depth: int = 12) -> List[Tuple[Action, float]]:
    """All legal player moves with evaluations, sorted descending (first =
    best). Evaluations are computed in a shared transposition table, so the
    cost is close to that of best_move."""
    assert s.turn == PLAYER, "not the player's turn"
    tt: dict = {}
    scored = [(a, _action_value(s, a, depth, tt)) for a in player_actions(s)]
    scored.sort(key=lambda av: av[1], reverse=True)
    return scored


def plan_turn(s: GameState, depth: int = 12, guard: int = 16) -> List[Action]:
    """Deterministic turn plan for known/deterministic actions. Stops at the
    first chance-action or shot."""
    s = s.clone()
    out: List[Action] = []
    for _ in range(guard):
        a, _v = best_move(s, depth)
        out.append(a)
        if a.kind is not Act.USE:
            break
        branches = apply_action(s, a)
        if len(branches) != 1:
            break                       # from here the outcome depends on chance
        s = branches[0][1]
    return out


# ============================ real_* helpers ============================
# For driving a REAL game: you observe outcomes and update the state.

def real_use(s: GameState, actor: int, item: Item,
             observed=None, steal: Optional[Item] = None) -> GameState:
    """Observed use of an item by actor `actor`. The turn does NOT end. The
    hand is adjusted right here; for ADRENALINE pass `steal` — adrenaline is
    removed from actor's hand and `steal` from the opponent's, then the stolen
    item is applied immediately.

    If the item wasn't found in the model (desync), it's silently assumed to
    have been in the hand: observed reality takes priority over the model.

    `observed`, depending on the item applied:
      MAGNIFYING_GLASS  bool | None      what the glass showed; None = a
                                         private reveal by the opponent, belief
                                         is left untouched
      BEER              bool             was the ejected shell live?
      BURNER_PHONE      (shell_no, bool) | None
                                         shell number IN GAME NUMBERING
                                         (current = #1, phone calls out 2..N)
                                         and live?; None = opponent's phone
      EXPIRED_MEDICINE  bool             did it work (+2)? otherwise -1
      others            None             deterministic public effect
    """
    s = s.clone()
    if item is Item.ADRENALINE:
        if steal is None:
            raise ValueError("for ADRENALINE, provide steal")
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
            raise ValueError("beer is public: need the ejected shell (live/blank)")
        if s.current_actual is None:
            _materialize(s, original_is_live=(observed ^ (s.invert_parity % 2 == 1)))
        if observed:
            s.live -= 1
        else:
            s.blank -= 1
        _advance_chamber(s)                  # turn stays with the actor
        return s

    if item is Item.BURNER_PHONE:
        if observed is None:
            # someone else's (dealer's) phone: the reveal is private. Record
            # the FACT of the knowledge: one of the offsets 1..n-1 is now
            # known to the actor. Resolved lazily by a chance-node in the
            # search (_resolve_pending_phone).
            if s.total() >= 2:
                s.actors[actor].pending_phone.append(
                    (tuple(range(1, s.total())), 0))
            return s
        shell_no, is_live = observed
        if not (2 <= shell_no <= s.total()):
            raise ValueError(f"shell number: 2..{s.total()} (current = #1)")
        s.actors[actor].phone[shell_no - 1] = is_live   # game numbering -> offset
        return s

    if item is Item.EXPIRED_MEDICINE:
        if observed is None:
            raise ValueError("medicine is public: need the outcome (worked or not)")
        a = s.actors[actor]
        a.hp = min(s.max_hp, a.hp + 2) if observed else a.hp - 1
        return s

    # cig / saw / cuff / inv — deterministic public effect;
    # resolve_item doesn't touch the hand (already removed above)
    return resolve_item(s, item, actor)[0][1]


def _remove_from_hand(s: GameState, actor: int, item: Item) -> None:
    hand = s.actors[actor].items
    if item in hand:
        hand.remove(item)


def real_reload(s: GameState, live: int, blank: int,
                new_player_items: List[Item] = (),
                new_dealer_items: List[Item] = (),
                player_first: bool = True) -> GameState:
    """New round: reloaded tube, reset table effects (saw, parity, handcuffs,
    private knowledge), deal new items, whose turn."""
    s = s.clone()
    s.live, s.blank = live, blank
    s.saw_active = False
    s.invert_parity = 0
    s.current_actual = None
    for a in s.actors:
        a.known_current = None
        a.phone.clear()
        a.pending_phone = []
        a.cuffed = False          # handcuffs are removed on reload
        a.just_uncuffed = False   # anti-chain doesn't carry across rounds
    s.actors[PLAYER].items = list(new_player_items)
    s.actors[DEALER].items = list(new_dealer_items)
    s.turn = PLAYER if player_first else DEALER
    return s


def real_use_deterministic(s: GameState, action: Action) -> GameState:
    """Legacy wrapper: deterministic item used on behalf of s.turn."""
    return real_use(s, s.turn, action.item, steal=action.steal)


def real_shot(s: GameState, at_self: bool, was_live: bool) -> GameState:
    s = s.clone()
    actor = s.turn
    # fix the observed truth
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


# ============================ Demo / regression ============================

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

    print("=== Inverter counter-bug regression ===")
    g = st(1, 3, 3, 3, 4, pitems=[Item.INVERTER], player_knows=False)
    g2 = real_use_deterministic(g, Action(Act.USE, Item.INVERTER))
    assert (g2.live, g2.blank) == (2, 2), (g2.live, g2.blank)
    g3 = real_shot(g2, at_self=False, was_live=True)
    assert (g3.live, g3.blank) == (1, 2), (g3.live, g3.blank)   # used to be 0/3
    print(f"1L/3B, known blank -> invert -> fire live: remaining {g3.live}L/{g3.blank}B  OK\n")

    print("=== Key scenarios ===")
    a = show("sure live, dealer 1 HP", st(2, 2, 3, 1, 4, player_knows=True))
    assert a == SHOOT_OPP

    a = show("sure blank + inverter + saw, dealer 2 HP",
             st(1, 3, 3, 2, 4, pitems=[Item.INVERTER, Item.HANDSAW], player_knows=False))
    assert a.item is Item.INVERTER or a.item is Item.HANDSAW

    a = show("NEW: unknown p=0.25, has inverter",
             st(1, 3, 4, 3, 4, pitems=[Item.INVERTER]))
    a = show("NEW: unknown p=0.25 @1HP, has beer (vs self-shot)",
             st(1, 3, 1, 3, 4, pitems=[Item.BEER]))
    a = show("NEW: p=0.75, dealer 2 HP, saw on a probable live",
             st(3, 1, 4, 2, 4, pitems=[Item.HANDSAW]))
    show("p=0.25, no items", st(1, 3, 4, 3, 4))
    show("p=0.75, no items", st(3, 1, 4, 3, 4))
    show("50/50, both 2/2 HP, DEALER has saw", st(1, 1, 2, 2, 2, ditems=[Item.HANDSAW]))
    show("50/50 @1HP", st(1, 1, 1, 3, 4))
    a = show("phone: 3 shells, offset1 known live, has beer",
             _phone_demo_state())
    show("adrenaline: dealer has inverter+saw, 50/50 shells",
         st(2, 2, 4, 3, 4, pitems=[Item.ADRENALINE], ditems=[Item.INVERTER, Item.HANDSAW]))

    print("\n=== Handcuffs anti-chain ===")
    g = st(2, 2, 4, 4, 4, pitems=[Item.HANDCUFFS, Item.HANDCUFFS])
    g = real_use_deterministic(g, Action(Act.USE, Item.HANDCUFFS))
    g = real_shot(g, at_self=False, was_live=True)     # dealer skips, our turn again
    assert g.turn == PLAYER and g.actors[DEALER].just_uncuffed
    acts = player_actions(g)
    assert not any(x.item is Item.HANDCUFFS for x in acts), "handcuffs chain should be forbidden"
    print("cuff -> shot -> skip: re-cuffing unavailable  OK")

    print("\n=== Turn plan (deterministic part) ===")
    g = st(1, 3, 3, 2, 4, pitems=[Item.INVERTER, Item.HANDSAW], player_knows=False)
    for i, a in enumerate(plan_turn(g), 1):
        print(f"   {i}. {a}")


def _phone_demo_state() -> GameState:
    g = st(2, 1, 3, 3, 4, pitems=[Item.BEER])
    g.actors[PLAYER].phone[1] = True     # the shell right after the current one is live
    return g


if __name__ == "__main__":
    _demo()
