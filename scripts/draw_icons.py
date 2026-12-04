#!/usr/bin/env python3
"""Draw the app's menu and recording icons: black line pictograms on transparent 512x512 PNGs.

    python3 scripts/draw_icons.py [--out relay_d/acquisition/qt_app/resources/icons] [--sheet sheet.png]

Black on purpose: the app redraws each icon in its button's text colour (IconTinter), so one set fits both themes.
Drawn here rather than taken from an icon set, so they carry no third-party licence. Needs Pillow.
"""

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw

SIZE, K = 512, 4  # drawn 4x larger, then downscaled: smooth edges
STROKE = 38  # line width at 512 px: about 2 px at the 24 px the menu shows
OUT = Path(__file__).resolve().parents[1] / "relay_d" / "acquisition" / "qt_app" / "resources" / "icons"


class Pen:
    def __init__(self):
        self.img = Image.new("RGBA", (SIZE * K, SIZE * K), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)

    @staticmethod
    def _p(points):
        return [(x * K, y * K) for x, y in points]

    def dot(self, c, r):
        x, y = c
        self.d.ellipse([(x - r) * K, (y - r) * K, (x + r) * K, (y + r) * K], fill="black")

    def line(self, points, width=STROKE, closed=False):
        pts = list(points) + ([points[0]] if closed else [])
        self.d.line(self._p(pts), fill="black", width=width * K, joint="curve")
        for p in (pts[0], pts[-1]) if not closed else ():
            self.dot(p, width / 2)  # round caps

    def circle(self, c, r, width=STROKE):
        x, y = c
        self.d.ellipse([(x - r) * K, (y - r) * K, (x + r) * K, (y + r) * K], outline="black", width=width * K)

    def arc(self, c, r, start, end, width=STROKE):
        """Clockwise from ``start`` to ``end`` degrees (0 = 3 o'clock, y down), with round caps."""
        x, y = c
        self.d.arc([(x - r) * K, (y - r) * K, (x + r) * K, (y + r) * K], start, end, fill="black", width=width * K)
        for a in (start, end):
            self.dot(_on_circle(c, r - width / 2, a), width / 2)

    def rrect(self, box, radius, width=STROKE, fill=False):
        self.d.rounded_rectangle([v * K for v in box], radius * K, outline="black", width=width * K,
                                 fill="black" if fill else None)

    def polygon(self, points):
        self.d.polygon(self._p(points), fill="black")

    def save(self, path):
        self.img.resize((SIZE, SIZE), Image.LANCZOS).save(path)


def _on_circle(c, r, deg):
    a = math.radians(deg)
    return c[0] + r * math.cos(a), c[1] + r * math.sin(a)


def arrow_arc(pen, c, r, start, end, head=70):
    """An arc ending in a filled arrowhead that points along the clockwise sweep."""
    pen.arc(c, r, start, end - 8)
    a = math.radians(end)
    mid = r - STROKE / 2
    tip_base = _on_circle(c, mid, end - 8)
    tangent = (-math.sin(a), math.cos(a))
    normal = (math.cos(a), math.sin(a))
    tip = (tip_base[0] + tangent[0] * head, tip_base[1] + tangent[1] * head)
    w = head * 0.75
    pen.polygon([tip, (tip_base[0] + normal[0] * w, tip_base[1] + normal[1] * w),
                 (tip_base[0] - normal[0] * w, tip_base[1] - normal[1] * w)])


# ---------------------------------------------------------------- the icons

def page_record(p):  # Start Recording: a video camera
    p.rrect((50, 150, 340, 362), 44)
    p.line([(340, 226), (462, 158), (462, 354), (340, 286)], closed=True)
    p.dot((118, 214), 22)


def page_data(p):  # Data Post Process: a database (the dataset)
    p.d.ellipse([90 * K, 60 * K, 422 * K, 170 * K], outline="black", width=STROKE * K)
    for y in (250, 340):
        p.d.arc([90 * K, (y - 55) * K, 422 * K, (y + 55) * K], 0, 180, fill="black", width=STROKE * K)
    p.line([(90 + STROKE / 2, 115), (90 + STROKE / 2, 340)])
    p.line([(422 - STROKE / 2, 115), (422 - STROKE / 2, 340)])
    for y in (430,):
        p.d.arc([90 * K, (y - 145) * K, 422 * K, (y - 35) * K], 0, 180, fill="black", width=STROKE * K)


def page_review(p):  # Review: an eye
    h, n = 150, 60
    upper = [(56 + 400 * i / n, 256 - h * math.sin(math.pi * i / n)) for i in range(n + 1)]
    lower = [(456 - 400 * i / n, 256 + h * math.sin(math.pi * i / n)) for i in range(1, n)]
    p.line(upper + lower, closed=True)
    p.circle((256, 256), 82)
    p.dot((256, 256), 30)


def page_train(p):  # Train: a small neural network
    layers = [(100, [150, 256, 362]), (256, [96, 202, 310, 416]), (412, [200, 312])]
    for (x1, ys1), (x2, ys2) in zip(layers, layers[1:]):
        for y1 in ys1:
            for y2 in ys2:
                p.line([(x1, y1), (x2, y2)], width=16)
    for x, ys in layers:
        for y in ys:
            p.dot((x, y), 38)


def page_run(p):  # Run: a robot arm with a gripper
    p.rrect((96, 420, 300, 470), 18, fill=True)  # base
    shoulder, elbow, wrist = (198, 380), (150, 226), (330, 140)
    p.line([shoulder, elbow, wrist], width=46)
    for j in (shoulder, elbow, wrist):
        p.dot(j, 40)
    p.line([wrist, (386, 196)], width=34)  # to the gripper
    p.line([(350, 232), (422, 160)], width=30)  # palm, across the arm
    p.line([(350, 232), (392, 274)], width=30)  # two parallel fingers
    p.line([(422, 160), (464, 202)], width=30)


def page_rl(p):  # RL: try, get a reward, improve: a loop around a target
    c = (256, 256)
    arrow_arc(p, c, 205, 200, 340)
    arrow_arc(p, c, 205, 20, 160)
    p.circle(c, 70, width=30)
    p.dot(c, 26)


def page_config(p):  # Import / Config: a configuration file
    p.line([(110, 46), (320, 46), (402, 128), (402, 466), (110, 466)], closed=True)
    p.line([(320, 46), (320, 128), (402, 128)], width=30)
    for y, x2 in ((222, 340), (300, 300), (378, 340)):
        p.line([(176, y), (x2, y)], width=30)


def page_settings(p):  # Settings: a gear
    c, pts = (256, 256), []
    for k in range(8):
        a = k * 45
        for r, da in ((168, -17), (214, -10), (214, 10), (168, 17)):
            pts.append(_on_circle(c, r, a + da))
    p.line(pts, closed=True)
    p.circle(c, 68)


def page_help(p):  # Help: a question mark in a circle
    p.circle((256, 256), 226)
    p.arc((256, 214), 78, 180, 40)
    end = _on_circle((256, 214), 78 - STROKE / 2, 40)
    p.line([end, (256, 290), (256, 318)])
    p.dot((256, 384), 26)


def record_start(p):  # Start Record: the record button
    p.circle((256, 256), 214)
    p.dot((256, 256), 116)


def record_stop(p):  # Stop Record: the stop button
    p.circle((256, 256), 214)
    p.rrect((166, 166, 346, 346), 26, width=1, fill=True)


ICONS = {f.__name__: f for f in (page_record, page_data, page_review, page_train, page_run, page_rl, page_config,
                                 page_settings, page_help, record_start, record_stop)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--sheet", type=Path, help="also write a contact sheet (all icons, light and dark, 24 and 96 px)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, draw in ICONS.items():
        pen = Pen()
        draw(pen)
        pen.save(args.out / f"{name}.png")
    if args.sheet:
        icons = [Image.open(args.out / f"{n}.png") for n in ICONS]
        sheet = Image.new("RGB", (len(icons) * 110 + 10, 2 * 150), "white")
        sheet.paste((40, 44, 52), (0, 150, sheet.width, 300))
        for i, icon in enumerate(icons):
            for row, colour in ((0, (0, 0, 0)), (1, (230, 230, 230))):
                tinted = Image.new("RGBA", icon.size, colour + (0,))
                tinted.putalpha(icon.getchannel("A"))
                sheet.paste(tinted.resize((96, 96), Image.LANCZOS), (10 + i * 110, row * 150 + 10), tinted.resize((96, 96), Image.LANCZOS))
                small = tinted.resize((24, 24), Image.LANCZOS)
                sheet.paste(small, (46 + i * 110, row * 150 + 116), small)
        sheet.save(args.sheet)
    print(f"{len(ICONS)} icons in {args.out}")


if __name__ == "__main__":
    main()
