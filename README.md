# Buckshot Roulette Solver

An expectimax solver + interactive TUI co-pilot for **Buckshot Roulette**
(the "Double or Nothing" mode). You play the real game (against a friend, an
opponent online, or in-game AI); this tool tracks the true game state from
your inputs and tells you the mathematically best move on every turn.

It does **not** automate or read the game in any way — you type in what
happens, it tells you what to do next.

## What's in this repo

| File | Purpose |
|---|---|
| `buckshot_don.py` | The engine: game rules, dealer AI model, expectimax search. Can run standalone (`python buckshot_don.py`) to print a regression/demo suite. |
| `main.py` | Interactive terminal driver. Ranks every legal move each turn and lets you pick one, then asks what actually happened and updates the tracked state. |

## How the solver works

- **Rules engine** (`apply_action`) — every action (shooting, using an item)
  is resolved as a set of `(probability, resulting_state)` branches. Random
  outcomes (an unknown shell, beer, magnifying glass, phone, expired
  medicine) are modeled as proper chance nodes.
- **Dealer model** (`dealer_policy`) — a deterministic approximation of the
  in-game AI's behavior (item priorities, when it shoots itself vs. you,
  etc.).
- **Search** (`search` / `best_move` / `ranked_moves`) — expectimax over your
  choices and the dealer's fixed policy, with a transposition table for
  speed. Returns every legal move for the current turn, ranked best-to-worst
  with a numeric score.
- Knowledge is tracked **per player** (your magnifying glass / phone results
  are private to you, the dealer's are private to them), and item value
  carrying over into the next game (on a won 3rd round) is factored into the
  evaluation.

## Requirements

- Python 3.10+ (uses `from __future__ import annotations` and `X | None`
  syntax)
- No third-party dependencies — standard library only
- Windows: uses `msvcrt` for arrow-key input. Linux/macOS: uses `termios`/`tty`.

## Running it

```bash
python main.py
```

You'll be asked for the current game/round number, HP, shell counts
(live/blank), and both players' items to initialize state. From then on:

- **On your turn**: the engine shows every legal move ranked `1` (best) to
  worst, each with a score. Pick one with `↑`/`↓` + `Enter`, or type its
  number + `Enter`. The engine only *advises* — you can always play a
  different move than the one it recommends; the tracked state stays honest
  because it updates from what you tell it actually happened, not from what
  it predicted.
- **On the dealer's turn**: type what the dealer did:
  - `sm` — dealer shot you
  - `ss` — dealer shot themselves
  - `u <code>` — dealer used an item (see item codes below)
  - `hp` — manually correct HP if you missed an event
- **After a shot**: you'll be asked whether the shell was live (`l`) or
  blank (`b`).
- **Item codes** (case-insensitive):

  | Code | Item |
  |---|---|
  | `g` | magnifying glass |
  | `c` | cigarettes |
  | `b` | beer |
  | `s` | handsaw |
  | `h` | handcuffs |
  | `i` | inverter |
  | `a` | adrenaline |
  | `p` | burner phone |
  | `m` | expired medicine |

- **Burner phone input** uses the game's own shell numbering: current shell
  is `#1` (never revealed by the phone), so `5 b` means "shell #5 is blank".
- Empty input accepts the default shown in `[brackets]`.
- Press `f` from the move menu (or type `hp` on the dealer's turn) to
  manually fix a player's HP if you missed tracking an event — safer than
  faking a shot to nudge the number.

The game loop runs start to finish across a full "Double or Nothing" session:
game → 3 rounds → win all 3 → choose whether to double up into the next game
(items carry over) or cash out.

A detailed log of every input, computed ranking, and full state dump is
written to `buckshot_YYYYMMDD_HHMMSS.log` in the working directory for later
review or debugging.

## Known limitations

- A round's reload (tube goes to 0 shells) is not searched past — the engine
  evaluates it as a leaf based on HP/items rather than simulating the new tube.
- `dealer_policy` is an approximation of the real game's AI; it may diverge
  from the actual dealer in edge cases.
- The real dealer's behavior isn't used to infer their private knowledge
  (e.g., a confident self-shot doesn't update our belief that they knew it
  was a blank).