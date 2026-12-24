"""Draw the Network-Information Toolbox (NIT) logo (the letters NIT drawn as a network) and write SVG, PNG and ICO files.

    python tools/make_icon.py

Writes nif_toolbox/resources/icon/nit_{black,white}.{svg,png,ico}: black for the
day theme and the exe, white for the night theme.
"""
import os
import sys

from PIL import Image
from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "nif_toolbox", "resources", "icon")

# The letters N, I and T drawn as small networks: nodes joined by edges (coordinates on a 256 grid).
TOP, BOT = 70, 186
NL, NR, IX, TL, TR = 38, 88, 128, 166, 220      # N left/right, I, T bar ends (stem at the middle)
TM = (TL + TR) // 2
NODES = {"n1": (NL, BOT), "n2": (NL, TOP), "n3": (NR, BOT), "n4": (NR, TOP),      # N
         "i1": (IX, TOP), "i2": (IX, BOT),                                        # I
         "t1": (TL, TOP), "t3": (TR, TOP), "t4": (TM, BOT)}                       # T
EDGES = [((NL, BOT), (NL, TOP)), ((NL, TOP), (NR, BOT)), ((NR, BOT), (NR, TOP)),
         ((IX, TOP), (IX, BOT)), ((TL, TOP), (TR, TOP)), ((TM, TOP), (TM, BOT))]


def svg(tile, ink):
    """Monochrome logo: NIT as an `ink` network on a `tile`-coloured rounded square."""
    lines = "".join(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>' for (x1, y1), (x2, y2) in EDGES)
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="12.5"/>' for x, y in NODES.values())
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">'
        f'<rect x="8" y="8" width="240" height="240" rx="56" fill="{tile}"/>'
        f'<g stroke="{ink}" stroke-width="11" stroke-linecap="butt">{lines}</g>'
        f'<g fill="{ink}">{dots}</g></svg>')


def render(text, size):
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(QByteArray(text.encode())).render(p, QRectF(0, 0, size, size))
    p.end()
    return img


VARIANTS = {"black": ("#111111", "#ffffff"),     # black tile, white network (day theme, exe icon)
            "white": ("#f4f4f4", "#111111")}     # white tile, black network (night theme)
SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def main():
    QGuiApplication.instance() or QGuiApplication(sys.argv)
    os.makedirs(OUT, exist_ok=True)
    for name, (tile, ink) in VARIANTS.items():
        text = svg(tile, ink)
        base = os.path.join(OUT, f"nit_{name}")
        with open(base + ".svg", "w", encoding="utf-8") as f:
            f.write(text)
        render(text, 256).save(base + ".png")
        Image.open(base + ".png").convert("RGBA").save(base + ".ico", sizes=SIZES)
    print("written to", OUT)


if __name__ == "__main__":
    main()
