"""Regenerate the README screenshots from real runs (cached after the first time).

    uv run python docs/make_screenshots.py

Each SVG is Rich's own export of what the CLI prints: nothing is edited by hand. A PNG
copy is rendered with headless Chrome or Edge when one is installed, because the GitHub
Marketplace does not display SVG images.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from rich.console import Console

from ragshift import load_config, run, shrink
from ragshift.ui import THEME, banner, render_run, render_shrink

HERE = Path(__file__).parent
ROOT = HERE.parent


BROWSERS = (
    "chrome",
    "msedge",
    "chromium",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)


def to_png(svg: Path) -> None:
    """Render `svg` to a PNG next to it at 2x, if a Chromium-based browser is available."""
    browser = next((b for b in BROWSERS if shutil.which(b) or Path(b).exists()), None)
    if browser is None:
        print("no Chrome or Edge found: PNG not rendered", file=sys.stderr)
        return
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg.read_text(encoding="utf-8"))
    assert m, "Rich SVG without a viewBox"
    w, h = (round(float(x)) + 1 for x in m.groups())
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(  # noqa: S603 - fixed arguments, local file
            [
                shutil.which(browser) or browser,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--user-data-dir={profile}",
                "--force-device-scale-factor=2",
                f"--window-size={w},{h}",
                "--default-background-color=00000000",
                f"--screenshot={svg.with_suffix('.png')}",
                svg.resolve().as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
    print(f"wrote {svg.with_suffix('.png')}", file=sys.stderr)


def capture(title: str, command: str, draw) -> None:
    console = Console(
        record=True, width=100, force_terminal=True, color_system="truecolor", theme=THEME
    )
    console.print(f"[dim]$[/dim] {command}")
    draw(console)
    out = HERE / f"{title}.svg"
    console.save_svg(str(out), title=command)
    print(f"wrote {out}", file=sys.stderr)
    to_png(out)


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
