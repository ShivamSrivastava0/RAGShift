"""Regenerate the README screenshots from real runs (cached after the first time).

    uv run python docs/make_screenshots.py

Each SVG is Rich's own export of what the CLI prints: nothing is edited by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console

from ragshift import load_config, run, shrink
from ragshift.ui import THEME, banner, render_run, render_shrink

HERE = Path(__file__).parent
ROOT = HERE.parent


def capture(title: str, command: str, draw) -> None:
    console = Console(
        record=True, width=100, force_terminal=True, color_system="truecolor", theme=THEME
    )
    console.print(f"[dim]$[/dim] {command}")
    draw(console)
    out = HERE / f"{title}.svg"
    console.save_svg(str(out), title=command)
    print(f"wrote {out}", file=sys.stderr)


def main() -> None:
    cfg = load_config(ROOT / "examples" / "shrink-fiqa.yaml")
    s = shrink(cfg, write=False)

    def draw_shrink(c: Console) -> None:
        banner(c, "shrink")
        render_shrink(c, s)

    capture("shrink", "ragshift shrink examples/shrink-fiqa.yaml", draw_shrink)

    if "--run" in sys.argv:
        rcfg = load_config(ROOT / "examples" / "scifact.yaml")
        r = run(rcfg, write=False)

        def draw_run(c: Console) -> None:
            banner(c, "migration check")
            render_run(c, r)

        capture("run", "ragshift run examples/scifact.yaml", draw_run)


if __name__ == "__main__":
    main()
