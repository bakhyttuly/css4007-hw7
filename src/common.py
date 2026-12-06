"""Shared helpers for Part D: environment, observation keys, table printing."""
import platform
import sys
from pathlib import Path

import gymnasium as gym

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
MAX_ACTIONS = 100          # safety limit on player actions per game
SUMS = range(4, 22)        # every player sum Gymnasium can show at a decision
DEALER = range(1, 11)


def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def key(obs):
    """Observation -> plain tuple (player_sum, dealer_card, usable_ace)."""
    return (int(obs[0]), int(obs[1]), int(obs[2]))


def grid(values, ace, fmt, missing="  .  ", sums=SUMS):
    """Markdown table: rows = player sum, columns = dealer card, for one ace flag.
    values: dict state -> value or None; missing entries print as `missing`."""
    head = "| sum \\ dealer | " + " | ".join("A" if d == 1 else str(d) for d in DEALER) + " |"
    lines = [head, "| ---: |" + " ---: |" * len(DEALER)]
    for s in sums:
        cells = []
        for d in DEALER:
            v = values.get((s, d, ace))
            cells.append(missing if v is None else fmt(v))
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_versions():
    import matplotlib
    import numpy
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    text = (f"python {sys.version.split()[0]} ({platform.platform()})\n"
            f"gymnasium {gym.__version__}\nnumpy {numpy.__version__}\nmatplotlib {matplotlib.__version__}\n"
            "environment: Blackjack-v1, natural=False, sab=False\n")
    (OUTPUTS / "versions.txt").write_text(text, encoding="utf-8")
