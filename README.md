#!/usr/bin/env python3
"""Christmas tree: a fir grows out of its pot at a window in Paris while a light winds up around it.

A 17.8 s seamless loop (9:16, 1080x1920, 60 fps) in pixel art. Python, numpy and GLSL
through moderngl, no 3D engine and no image files.

  1. Sprout   - the pot glows in front of the Eiffel Tower and a tree comes out of it.
  2. Light    - a spark climbs the tree in a spiral and leaves bulbs, snow and ornaments.
  3. Midnight - the clock strikes twelve, the star turns on and a golden firework opens.
  4. Return   - the spark winds back down, the tree sinks with it and the pot glows again.

  python christmas_tree.py                                # live preview
  python christmas_tree.py --snap 0,4.5,9.5 --out snaps
  python christmas_tree.py --video christmas_tree.mp4     # needs ffmpeg
"""
import argparse
import math
import os
import subprocess
import time

import moderngl
import numpy as np
import pygame

W, H, FPS, CELL = 1080, 1920, 60, 4
GW, GH = W // CELL, H // CELL                   # everything is painted on a 270x480 grid
FRAMES = 1070                                   # 8 bars at 107.7 BPM, 17.83 s

# the scene was timed at 125 BPM and is played slower; every time below is in seconds of that faster clock
T_END = 922 / FPS
PACE = 922 / FRAMES
BAR = T_END / 8
BEAT = BAR / 4
DROP = 3 * BAR                                  # midnight
SWELL = 16 * BEAT                               # a slow wave of light climbs the bulbs
DARK = 5 * BAR + 1.5                            # the last firework is gone
SEAM = 4 * BEAT                                 # the next tree sprouts this long before the end
START = 936                                     # the video opens on this frame: empty pot, whole tower
POSE = 4                                        # the sky moves in steps of 4 frames, tree and light at 60 fps

TAN, SHIFT, DIST = .485, -.10, 10.25            # camera: field of view, vertical shift, distance


def ease(a, b, x):
    k = np.clip((x - a) / (b - a), 0, 1)
    return float(k * k * (3 - 2 * k))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---- formulas of the tree

def fir(y, foot=232, tip=410, wide=70):
    """half width of the tree at a height"""
    h = np.clip((tip - y) / (tip - foot), 0, 1)
    return 3 + wide * h ** .92


def spiral(u, turns=7.5):
    """the way of the light, u = 0 at the foot and 1 at the top"""
    y = 250 + 156 * u
    a = 2 * np.pi * turns * u
    x = fir(y) * np.sin(a)
    z = np.cos(a)
    return x, y - .23 * fir(y) * z, z


def sprout(s, start, life=.95):
    """when a bough has grown to the part s of its length"""
    return start + life * (1 - np.sqrt(1 - s))


def swell(h, beat):
    """brightness of the wave at height h"""
    return np.exp(-((h - beat / 4) / .16) ** 2)


def spark(t, vx, vy):
    """a grain that is thrown off, slowed by the air and falls"""
    x = vx * (1 - np.exp(-2 * t)) / 2
    return x, vy * t - 34 * t ** 2


# ---- the tree
#
# paint() draws the tree once, stroke by stroke, and notes when every cell is born and when it goes.
# Tree.at(t) then gives (tone + 1, kind, freshness, light) per cell for one moment.
# kind: 1 bough   2 bulb   3 ornament   4 star on top   5 pot and presents   6 rim of the pot   7 wire

CX, FOOT = 135, 186                             # middle of the picture, bottom of the pot
LOW, TOP, WIDE = 232, 410, 70                   # foot, tip and half width, the defaults of fir
RED, COPPER, GOLD, PINE, IVORY, WARM, SNOW, BERRY = range(0, 40, 5)      # five tones each, see PAL

SPRITES = {
    "cane": ("..rrww..", ".rrwwrr.", "ww...rrw", "wr....ww", "rr....wr", ".......r", ".......r", "......ww", "......wr", "......rr", "......rw", "......ww", "......wr", "......rr", "......rw"),
    "man": ("....ggg....", "...bBBBb...", "..bBeBeBb..", "..bBBBBBb..", "...bwwwb...", ".bbbBBBbbb.", "bBwBBrBBwBb", "bBwBBBBBwBb", ".bbbBrBbbb.", "...bBBBb...", "..bBBBBBb..", ".bBBbbbBBb.", ".bwwb.bwwb.", ".bbb...bbb."),
    "bell": ("....h....", "...gGg...", "..gGGHg..", ".ggGGHGg.", ".ggGGHGg.", ".ggGGHGg.", ".ggGGHGg.", "ggGGGHHGg", "hhhhhhhhh", "...rRr...", "....r...."),
    "bow": (".rrr...rrr.", "rRRRr.rRRRr", "rRrRRrRRrRr", "rRRRrRrRRRr", ".rrrrRrrrr.", "...rRrRr...", "..rRr.rRr..", ".rRr...rRr.", ".rr.....rr."),
    "flake": ("....S....", ".s..S..s.", "..s.S.s..", "...sSs...", "SSSSSSSSS", "...sSs...", "..s.S.s..", ".s..S..s.", "....S...."),
}
BOW = (".333...443.", "31133.34114", "32113234123", ".3333233433", "...21323...", "..21...23..")
SMALL_BOW = (".33.44.", "3.323.4", ".33234.")
INK = dict(r=BERRY + 1, R=BERRY + 3, w=IVORY + 3, b=WARM, B=WARM + 2, e=RED, g=GOLD + 1, G=GOLD + 2, H=GOLD + 4, h=GOLD + 1, s=SNOW + 3, S=SNOW + 4)


# the running light: when it passes every point of the spiral, upward and on the way back
U = np.linspace(0, 1, 6000)
PX, PY, PZ = spiral(U)
# it crosses the front of the tree on the beat: every second one at first, then on every one
way = np.interp(U * 7.5, (0, 1, 2, 3, 4, 5, 6, 7, 7.5), (-.7, 2, 4, 6, 7.7, 9, 10, 11, 11.5))
way = np.convolve(np.pad(way, 240, mode="reflect", reflect_type="odd"), np.ones(481) / 481, "valid")
T_UP = way * BEAT


def droop(y):
    """height of the tip whose boughs are as wide at y as the grown tree"""
    return y + 66 * (fir(y) / (3 + WIDE)) ** .78 + 8


# the way back is led by the tip of the tree: one even speed, then slower and slower until it is in the earth
FOLD = 19.8 * BEAT, 27.7 * BEAT
_s = np.linspace(0, 1, 800)
_v = np.interp(_s, (0, .10, .50, 1), (.25, 1, 1, .10))
_h = np.append(0, np.cumsum((_v[1:] + _v[:-1]) / 2))
TIPS = droop(TOP - 4.) - (droop(TOP - 4.) - FOOT - 30) * _h / _h[-1]
WHEN = FOLD[0] + (FOLD[1] - FOLD[0]) * _s
T_DOWN = np.interp(-droop(250 + 156 * U), -TIPS, WHEN)             # the light keeps its place on the cone
CURL = FOLD[1] - T_DOWN[0]
CLIMB, SINK = (T_UP[0], T_UP[-1]), (T_DOWN[-1], T_DOWN[0])
LAND = -3.7 * BEAT                  # the next tree breaks through the earth
EVER = -99., 99.


def descent(t):
    """down in calm turns, always on the boughs that are left, and into the earth"""
    x, y, z = spiral(np.interp(-t, -T_DOWN, U), 4.5)
    q = np.clip((t - SINK[1]) / CURL, 0, 1)
    tall = np.clip((np.interp(t, WHEN, TIPS) - FOOT - 30) / (droop(250) - FOOT - 30), 0, 1)
    a, r = -2 * np.pi * 2.6 * (1 - (1 - q) ** 1.7), fir(250) * tall ** 1.15
    on = q > 0
    return np.where(on, r * np.sin(a), x), np.where(on, 225 + 25 * tall - .23 * r * np.cos(a), y), np.where(on, np.cos(a), z)


def reach(y):
    """when the light climbs past a height"""
    return float(np.interp(y, 250 + 156 * U, T_UP))


def leave(y):
    """when it comes down past a height"""
    return float(np.interp(y, 250 + 156 * U, T_DOWN))


# the tip of the young tree: far ahead of the light at the foot, close to it at the top
_y = np.linspace(LOW - 2, TOP - 4, 400)
_up = np.append((FOOT + 30, FOOT + 44), droop(_y))
_tu = np.append((LAND + .02, LAND + .32), np.interp(_y, 250 + 156 * U, T_UP) - .22)


def tip(h):
    """when the tip of the growing tree reaches a height"""
    return float(np.interp(h, _up, _tu))


def sink(h):
    """when the tip comes down to it again"""
    return float(np.interp(-h, -TIPS, WHEN)) + .06


def paint():
    log, when = [], list(EVER)
    rough = np.random.default_rng(7).uniform(-3, 3, (GH, GW))
    grow = [False]

    def span(a, b):
        when[:] = a, b
    g = np.random.default_rng(12)
    idx, kind, bulb = np.full((GH, GW), -1), np.zeros((GH, GW), int), []

    def dot(x, y, i, k):
        x, y = int(math.floor(x)), int(math.floor(y))
        if 11 <= x < 259 and 0 <= y < GH:
            idx[y, x], kind[y, x] = i, k
            a, b = when
            if grow[0]:
                # at every moment the green is a pointed fir, never a cut one
                h = y + 66 * (max(abs(x - CX) + rough[y, x], 0) / (3 + WIDE)) ** .78
                a, b = max(a, tip(h)), min(b, sink(h))
            log.append((y * GW + x, i, k, a, b))

    def tone(x, y, t):
        return PINE + int(np.clip(math.floor(t + .5), 0, 4))

    # earth in the pot
    for y in range(FOOT + 36, FOOT + 41):
        for x in range(-17, 18):
            if abs(x) <= 17.5 * math.sqrt(1 - ((y - FOOT - 36) / 5) ** 2):
                dot(CX + x, y, GOLD + (1 if g.random() < .16 else 0) if y < FOOT + 39 else RED + (g.random() < .3), 5)
    # glazed pot with a golden band and a ribbon
    for y in range(0, 37):
        r = 14.5 + 4.5 * (y / 36) ** .8 + (2 if y > 31 else 0)
        for x in range(-22, 23):
            if abs(x + .5) > r:
                continue
            u = (x + .5) / r
            t = 1.35 + 1.5 * u - 1.0 * u ** 4 * (u > 0) + (.8 if y > 31 else 0) - (.8 if y < 3 or y == 31 else 0)
            i = BERRY + int(np.clip(round(t), 0, 3))
            if y in (24, 25) or y in (9, 10):
                i = GOLD + int(np.clip(round(t + .3), 0, 4))
            elif 11 <= y <= 23 and (x + 40 + abs(y - 17)) % 8 == 0:
                i = GOLD + int(np.clip(round(t), 0, 3))
            if .42 < u < .56 and 12 < y < 30 and y != 24 and y != 25:
                i = BERRY + 3
            dot(CX + x, FOOT + y, i, 6 if y == 36 else 5)
    # trunk
    for y in range(FOOT + 37, TOP + 2):
        r = 4.5 * (1 - (y - FOOT) / (TOP + 14 - FOOT))
        for x in range(-4, 5):
            if abs(x) <= r:
                span(tip(y - 7) + .16 * (y > LOW + 14) + .26 * max(abs(x) - .5, 0), sink(y - 5) - .02 * abs(x))
                dot(CX + x, y, PINE + (3 if x > 0 else 2), 1)
    # the sprout wears needles down to the earth until the boughs hide it
    for y in range(FOOT + 38, LOW + 16):
        n = 1 + int(6 * (1 - (y - FOOT - 38) / 24) + 2 * g.random())
        for q in range(-n, n + 1):
            if abs(q) > 1:
                span(tip(y - 3) + .045 * abs(q), sink(y - 3))
                dot(CX + q, y - abs(q) // 3, PINE + (3 if (q > 0) + g.random() > .9 else 1 + (y % 3 == 0)), 1)
    idx[LOW + 14:] = -1                                            # the stem is only seen while the boughs are still short
    kind[LOW + 14:] = 0
    # boughs, from the lowest storey up; in every storey the ones that face us come last
    grow[0], tiers = True, 12
    for i in range(tiers):
        f = i / (tiers - 1)
        y0 = LOW + 15 + (TOP - LOW - 12) * f ** .93
        w = float(fir(y0 - 13)) * (1 if i % 2 else .94)
        born, gone = tip(y0 - 8), sink(y0 - 14)
        for yy in range(int(y0 - 14 - w * .16), int(y0 + 4)):      # darkness between the boughs
            for x in range(int(-w * .74), int(w * .74) + 1):
                if abs(x) < fir(yy) * .72 and (yy - y0) > -14 - w * .16 * math.sqrt(max(1 - (x / w) ** 2, 0)) and idx[yy, CX + x] < 0:
                    span(sprout(min(abs(x) / w * 1.25, 1), born + .38), gone + .30 * (1 - abs(x) / w))
                    dot(CX + x, yy, PINE, 1)
        n = int(7 + w / 5)
        fan = np.linspace(-1, 1, n) + g.normal(0, .035, n)
        if i == 0:                                                 # a closed skirt over the rim of the pot
            fan = np.append(fan, np.linspace(-.36, .36, 11) + g.normal(0, .015, 11))
        for a in sorted(fan, key=lambda v: -abs(v)):
            front = math.sqrt(max(1 - a * a, 0))
            L = w * g.uniform(.90, 1.07)
            ex, ey = a * L, -(9 + .22 * L * front + .10 * L)
            steps = int(math.hypot(ex, ey) * 1.3) + 3
            side = .38 * abs(a) + .12 * a                          # the moon stands behind the tree
            late = g.uniform(0, .12)
            for s in np.linspace(.12, 1, steps):
                span(sprout(s, born + late), gone + late + .42 * (1 - s) ** .8)
                x, y = CX + ex * s, y0 + ey * s ** 1.5 + 2.5 * max(s - .8, 0) * 5 * (1 - front * .6)
                dx, dy = ex, ey * 1.5 * s ** .5
                d = math.hypot(dx, dy) + 1e-6
                dx, dy = dx / d, dy / d
                size = (6.8 - 3.6 * s) * (.60 + .45 * w / WIDE)
                for q in (-1, 1):
                    nx, ny = dx * .72 - q * dy * .70, dy * .72 + q * dx * .70 - .18
                    up = ny > 0
                    b = .35 + 1.55 * s + side + (.65 if up else -.35) + g.normal(0, .38)
                    m = max(int(size * g.uniform(.7, 1.15)), 1)
                    for j in range(m + 1):
                        dot(x + nx * j, y + ny * j, tone(x, y, b + (.55 if j == m else 0) - (.7 if j == 0 else 0)), 1)
            # snow rests on the tip of a bough
            if g.random() < .62:
                m = int(g.integers(3, 7) * (.55 + .5 * w / WIDE))
                for q in range(-m, m + 1):
                    span(reach(y0 + ey + .2 * w * front) + .10 + late + .04 * abs(q), gone + late)      # the light leaves snow behind
                    X, Y = CX + ex * .93 + q, y0 + ey * .93 + 2.2 + (1 - abs(q) / (m + 1)) * 1.6
                    dot(X, Y, SNOW + (4 if a > -.2 else 3), 1)
                    dot(X, Y - 1, SNOW + 2, 1)
    # leader
    for y in range(TOP - 10, TOP + 5):
        for x in (-1, 0, 1):
            if abs(x) <= (TOP + 5 - y) / 7:
                span(tip(y) - .05, sink(y))
                dot(CX + x, y, PINE + 2 + (x > 0), 1)
    tree = idx >= 0
    # the lowest boughs hang over the rim and shade the pot below them
    grow[0] = False
    span(tip(LOW + 7) + .45, sink(LOW + 1))
    for x in range(CX - 22, CX + 23):
        y = FOOT + 37
        while kind[y - 1, x] == 1:
            y -= 1
        for d in range(1, 6):
            i = idx[y - d, x]
            if kind[y - d, x] in (5, 6) and i % 5 > 0 and (d < 4 or (x + d) % 2):
                dot(x, y - d, i - 1, 5)

    # one string of lights winds round the cone from the pot to the star; only its near side is painted
    span(CLIMB[0], SINK[1])
    last = -99.
    run = np.append(0, np.cumsum(np.hypot(np.diff(PX), np.diff(PY))))
    for n in np.flatnonzero(PZ > -.12):
        X, Y = int(math.floor(CX + PX[n])), int(math.floor(PY[n]))
        if not (11 <= X < 259) or not tree[Y, X]:
            continue
        span(T_UP[n], T_DOWN[n])
        if kind[Y, X] not in (2, 7):
            dot(X, Y, COPPER + 1, 7)
            if tree[Y - 1, X] and kind[Y - 1, X] == 1:
                dot(X, Y - 1, PINE, 1)
        if run[n] - last >= 6.5 + 3.5 * max(PZ[n], 0) * min(fir(Y) / 40, 1):
            last = run[n]
            bulb.append((X, Y, n))

    taken, seen = [], []
    free = lambda x, y, r: all(math.hypot(x - a, y - b) > r + c for a, b, c in taken)

    pop = [0, 0, 1, 0, 0]

    def hang(x, y, i, k=3):
        """a cell of an ornament: it opens from its middle and closes again"""
        l = min(math.hypot(x - pop[0], y - pop[1]) / pop[2], 1.4)
        span(pop[3] + .20 * l, pop[4] + .16 * (1.4 - l))
        dot(x, y, i, k)

    def shade(x, y, r):
        for yy in range(-r - 3, r + 2):
            for xx in range(-r - 2, r + 2):
                if math.hypot(xx + .6, yy + 1.2) < r + 1.6:
                    X, Y = x + xx, y + yy
                    if kind[Y, X] == 1:
                        hang(X, Y, PINE, 1)

    def ball(x, y, r, ramp):
        shade(x, y, r)
        for yy in range(-r - 1, r + 2):
            for xx in range(-r - 1, r + 2):
                l = math.hypot(xx, yy) / (r + .35)
                if l > 1:
                    continue
                t = 2.0 + 1.7 * (xx * .55 + yy * .75) / r - .5 * (l > .8)
                if yy < -r * .3 and xx < 0 and l > .72:
                    t = 1.6                                        # light of the table from below
                hang(x + xx, y + yy, ramp + int(np.clip(round(t), 0, 3)), 3)
        o = max(r // 2, 1)
        hang(x + o, y + o, ramp + 4, 3)
        if r > 3:
            hang(x + o - 1, y + o, ramp + 4, 3)
            hang(x + o, y + o - 1, ramp + 4, 3)
        for xx in (-1, 0, 1):
            hang(x + xx, y + r + 1, GOLD + 2, 3)
        hang(x, y + r + 2, GOLD + 1, 3)

    def sprite(name, x, y):
        rows = SPRITES[name]
        for j, line in enumerate(rows):
            for i, ch in enumerate(line):
                for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1)):
                    X, Y = x + i - len(line) // 2 + a, y - j + len(rows) // 2 + b
                    if ch != "." and kind[Y, X] == 1:
                        hang(X, Y, PINE, 1)
        for j, line in enumerate(rows):
            for i, ch in enumerate(line):
                if ch != ".":
                    hang(x + i - len(line) // 2, y - j + len(rows) // 2, INK[ch], 3)

    # big ones choose their place first
    todo = [8, 7, "man", 6, "cane", "bell", 7, "bow", 5, "flake", "man", 6, 6, "cane", "bow", 6, "bell", "flake", "man", 5, 5, "cane", "bow", 5, 5, "bell", 5, 4, "flake", 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3]
    ramps = (BERRY, GOLD, SNOW, BERRY, IVORY, GOLD, BERRY)
    for n, what in enumerate(todo):
        r = what + 1.5 if isinstance(what, int) else 8.4
        for _ in range(6000):
            y = g.uniform(LOW + 4, TOP - 20)
            w = float(fir(y)) * .86 - r
            if w <= 0:
                continue
            x = CX + g.uniform(-w, w)
            if any(k == what and math.hypot(x - a, y - b) < 52 for k, a, b in seen):
                continue
            m = int(r) if isinstance(what, int) else 5
            box = kind[int(y) - (m if isinstance(what, int) else 7):int(y) + m + 3, int(x) - m:int(x) + m + 1]
            if free(x, y, r + .5) and not (box == 7).any():        # ornaments hang between the windings
                taken.append((x, y, r))
                if not isinstance(what, int):
                    seen.append((what, x, y))
                pop[:] = x, y, r, reach(y + .20 * fir(y)) + g.uniform(.05, .35), leave(y + .20 * fir(y)) + g.uniform(-.16, -.04)
                ball(int(x), int(y), what, ramps[n % len(ramps)]) if isinstance(what, int) else sprite(what, int(x), int(y))
                break

    lamps = []
    for m, (X, Y, n) in enumerate(bulb):
        ramp = (GOLD + 2, BERRY + 2, IVORY + 4, GOLD + 2, SNOW + 3)[m % 5]
        if (kind[Y - 2:Y + 3, X - 1:X + 3] == 3).any():
            continue
        span(T_UP[n], T_DOWN[n])
        for a in range(-1, 3):
            for b in range(-2, 2):
                if kind[Y + b, X + a] == 1:
                    dot(X + a, Y + b, PINE, 1)
        for a, b in ((0, 0), (1, 0), (0, -1), (1, -1)):
            dot(X + a, Y + b, ramp, 2)
        lamps.append((X, Y, n))

    # the star: five points, every point folded into a lit and a shaded half
    sx, sy = CX, TOP + 8
    for y in range(-13, 14):
        for x in range(-13, 14):
            an, l = math.atan2(x, y), math.hypot(x, y)
            q = (an + math.pi / 5) % (2 * math.pi / 5) - math.pi / 5
            if l * (math.cos(q) + 1.02 * abs(math.sin(q))) <= 11.6 * (1 - .62 * abs(q) / .63 * .55):
                span(5.12 + .024 * l, SINK[0] + .25 - .016 * l)
                dot(sx + x, sy + y, GOLD + (1 if q < 0 else 3) + (1 if l < 3 else 0), 4)

    span(*EVER)

    def gift(x, y, w, h, paper, band, dots=False):
        """a box with a lid that stands over its edge, a ribbon and a tied bow; the candle lights it from the right"""
        mid, lid = x + w // 2, 4 if h > 11 else 3
        for b in range(h + 2):
            top, cap = b >= h, b >= h - lid
            out = 1 if cap and b <= h else 0
            for a in range(-out, w + out):
                u = a / (w - 1)
                t = 1.2 + 1.5 * u - (.9 if b == 0 else 0) + (.5 if cap else 0) + (1.0 if top else 0) - (1.1 if b == h - lid - 1 else 0)
                ribbon = abs(x + a - mid) <= (1 if w > 14 else .5)
                if dots and not ribbon and not top and (a + 2 * (b // 3 % 2)) % 5 == 2 and b % 3 == 1:
                    dot(x + a, y + b, band + int(np.clip(round(t - .2), 0, 3)), 5)
                else:
                    dot(x + a, y + b, (band if ribbon else paper) + int(np.clip(round(t + (.4 if ribbon else 0)), 0, 4 if ribbon else 3)), 5)
        rows = BOW if w > 14 else SMALL_BOW
        for j, line in enumerate(rows):
            for i, ch in enumerate(line):
                if ch != ".":
                    dot(mid + i - len(line) // 2, y + h + len(rows) - j, band + int(ch), 5)

    gift(104, 182, 18, 14, IVORY, BERRY, True)
    gift(147, 181, 21, 16, PINE, GOLD)
    gift(152, 199, 12, 8, SNOW, GOLD)
    return np.array(log), lamps


GY, GX = np.mgrid[-10:11, -10:11]
HALO = np.exp(-(GX ** 2 + GY ** 2) / 15.)


class Tree:
    def __init__(self):
        log, self.lamps = paint()
        self.cell, self.idx, self.kind = (log[:, i].astype(int) for i in range(3))
        self.born, self.gone = log[:, 3], log[:, 4]
        g = np.random.default_rng(4)
        n = 2600
        up = np.arange(n) < n * .62
        t = np.where(up, CLIMB[0] + (CLIMB[1] - CLIMB[0]) * g.random(n), SINK[0] + (SINK[1] + .7 * CURL - SINK[0]) * g.random(n))
        u = np.where(up, np.interp(t, T_UP, U), np.interp(-t, -T_DOWN, U))
        self.embers = g.uniform(SINK[1] + .85 * CURL - T_END, LAND + .45, 60), g.normal(0, 5, 60), g.normal(0, 4, 60), g.uniform(12, 34, 60), g.random(60)
        self.sparks = t, *(np.where(up, a, b) for a, b in zip(spiral(u), descent(t))), g.normal(0, 17, n), g.uniform(-4, 30, n), g.uniform(.35, 1.25, n), g.random(n)

    def light(self, t):
        """place on the spiral, or None"""
        if CLIMB[0] <= t <= CLIMB[1]:
            return float(np.interp(t, T_UP, U))
        if SINK[0] <= t <= SINK[1] + CURL:
            return float(np.interp(-t, -T_DOWN, U))

    def at(self, t):
        here = np.flatnonzero((self.born <= t) & (self.gone > t))
        top = np.full(GH * GW, -1)
        top[self.cell[here]] = here                                # the last stroke covers the earlier ones
        on = top >= 0
        out, run = np.zeros((GH * GW, 4), "f4"), np.zeros(GH * GW, "f4")
        k = top[on]
        out[on, 0], out[on, 1] = self.idx[k] + 1, self.kind[k]
        out[on, 2] = np.clip(1 - (t - self.born[k]) / .20, 0, 1)
        out = out.reshape(GH, GW, 4)
        full = on.reshape(GH, GW)

        # bulbs breathe upward along the string; after midnight one slow swell climbs the tree
        lit, w = 0, np.zeros((GH + 40, GW + 40), "f4")
        for X, Y, n in self.lamps:
            if T_UP[n] <= t < T_DOWN[n]:
                b = .82 + .18 * math.sin(2 * math.pi * (9 * U[n] - 1.04 * t)) + .9 * math.exp(-(t - T_UP[n]) / .25)
                b += 1.0 * float(swell((Y - LOW) / (TOP - LOW), (t - SWELL) / BEAT))
                w[Y + 10:Y + 31, X + 10:X + 31] += HALO * b * .95
                lit += 1
        light = np.minimum(w[20:-20, 20:-20], 1.5)

        def add(x, y, v, z=None):
            """light on whole cells; what is behind the tree stays hidden"""
            x, y = np.floor(CX + x).astype(int), np.floor(y).astype(int)
            ok = (x >= 11) & (x < 259) & (y >= 199) & (y < GH)
            x, y, v = x[ok], y[ok], v[ok]
            if z is not None:
                v = np.where((z[ok] > -.12) | ~full[y, x], v, 0)
            np.maximum.at(run, y * GW + x, v.astype("f4"))

        u, head = self.light(t), None
        if u is not None:
            up = t < 8
            back = np.linspace(0, .62, 700)
            past = np.clip(t - back, *(CLIMB if up else (SINK[0], SINK[1] + CURL)))
            x, y, z = spiral(np.interp(past, T_UP, U)) if up else descent(past)
            glow = 1.9 * np.exp(-back / .15) * (1 if up else 1 - .55 * np.clip((t - SINK[1] - .75 * CURL) / (.25 * CURL), 0, 1))
            add(x, y, glow, z)
            add(x, y - 1, glow * .55 * np.exp(-back / .10), z)
            add(x, y + 1, glow * .55 * np.exp(-back / .10), z)
            x, y, z = (float(q) for q in (spiral(np.array(u)) if up else descent(np.array(t))))
            near = .55 + .45 * z if z > -.12 else .30
            yy, xx = np.mgrid[:GH, :GW]
            light = light + 2.0 * near * np.exp(-((xx - CX - x) ** 2 + (yy - y) ** 2) / 210.)
            if z > -.12 or not full[int(y), int(np.clip(CX + x, 0, GW - 1))]:
                head = CX + x, y
        # the light sinks into the earth, glows there like an ember, and the next tree sprouts from it
        s = t - T_END if t > 8 else t
        env = float(np.interp(s, (SINK[1] + .72 * CURL - T_END, SINK[1] + CURL - T_END, LAND - .10, LAND + .16, LAND + 1.0), (0, .75, .80, 1, 0)))
        if env > 0:
            y, x = np.mgrid[FOOT + 37:FOOT + 42, -15:16]
            add(x.ravel(), y.ravel(), (1.5 * env * np.exp(-(x / (3 + 5 * env)) ** 2 - ((y - FOOT - 38) / 2.2) ** 2)).ravel())
            yy, xx = np.mgrid[:GH, :GW]
            light = light + 1.6 * env * np.exp(-((xx - CX) ** 2 + (yy - FOOT - 42) ** 2) / 260.)
        t1, x1, vx, vy, r = self.embers
        a = s - t1
        on = (a > 0) & (a < .5 + .7 * r)
        a = a[on]
        add(x1[on] + vx[on] * a + 1.5 * np.sin(5 * a + 9 * r[on]), FOOT + 39 + vy[on] * a, (1 - a / (.5 + .7 * r[on])) * (.25 + .7 * r[on]))
        t0, x0, y0, z0, vx, vy, life, r = self.sparks
        a = t - t0
        on = (a > 0) & (a < life)
        dx, dy = spark(a[on], vx[on], vy[on])
        add(x0[on] + dx, y0[on] + dy, (1 - a[on] / life[on]) ** 1.5 * (.25 + 1.1 * r[on] ** 2), z0[on])
        out[..., 3] = light
        return out, run.reshape(GH, GW), lit / len(self.lamps), head


# ---- shaders

NOISE = '''
float h2(vec2 p) {
    vec3 q = fract(vec3(p.xyx)*.1031);
    q += dot(q, q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float vn(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f*f*(3.-2.*f);
    return mix(mix(h2(i), h2(i+vec2(1, 0)), f.x), mix(h2(i+vec2(0, 1)), h2(i+vec2(1, 1)), f.x), f.y);
}
'''

PAINT = '''
vec3 hx(int h) {
    return pow(vec3(float(h>>16&255), float(h>>8&255), float(h&255))/255., vec3(2.2));
}
vec3 five(float t, int a, int b, int c, int d, int e) {
    int i = int(clamp(t, 0., 4.));
    return hx(i == 0 ? a : i == 1 ? b : i == 2 ? c : i == 3 ? d : e);
}
const int PAL[40] = int[40](
    0x220C34, 0x5C1038, 0xA81C34, 0xDC3A34, 0xFF8258,     // red
    0x5A1236, 0xA0301E, 0xE06C18, 0xFFB030, 0xFFE88A,     // copper
    0x5E2A1E, 0xA85A1C, 0xE8942A, 0xFFCE58, 0xFFF6CC,     // gold
    0x0A1430, 0x0F2A3E, 0x1A4A48, 0x3C7454, 0x94B476,     // pine
    0x3A3468, 0x7A6E9E, 0xBCAEC4, 0xF2E2D2, 0xFFFAEC,     // ivory
    0x7A2E2C, 0xC25A34, 0xF2944A, 0xFFC27A, 0xFFE8B8,     // gingerbread and candle light
    0x2C3A78, 0x5468B0, 0x8CA2DC, 0xC4D4F8, 0xF4F8FF,     // snow
    0x34081E, 0x9A1420, 0xEC3222, 0xFF6A3E, 0xFFF0DC);    // berry red
vec3 pal(float i) {
    return hx(PAL[int(i+.5)]);
}
float bayer(ivec2 p) {
    int x = p.x&3, y = p.y&3;
    int m[16] = int[16](0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
    return (float(m[y*4+x])+.5)/16.;
}
'''

QUAD = '''#version 430
out vec2 uv;
void main() {
    vec2 p = vec2(gl_VertexID&1, gl_VertexID>>1)*2.;
    uv = p;
    gl_Position = vec4(p*2.-1., 0, 1);
}
'''

DOWN = '''#version 430
in vec2 uv;
uniform sampler2D S;
out vec4 o;
void main() {
    vec2 t = 1./vec2(textureSize(S, 0));
    vec4 c = texture(S, uv)*4.;
    for (int i = 0; i<4; i++) c += texture(S, uv+t*vec2(i&1, i>>1)*2.-t);
    for (int i = 0; i<4; i++) c += texture(S, uv+t*(vec2(i&1, i>>1)*4.-2.))*.5;
    o = c/10.;
}
'''

UP = '''#version 430
in vec2 uv;
uniform sampler2D S, B;
uniform float K;
out vec4 o;
void main() {
    vec2 t = 1./vec2(textureSize(S, 0));
    vec4 c = vec4(0);
    for (int y = -1; y<2; y++) for (int x = -1;x<2;x++) c += texture(S, uv+t*vec2(x, y))
        *float((2-abs(x))*(2-abs(y)));
    o = texture(B, uv)+c/16.*K;
}
'''

# The room: night sky, moon, snow, the roofs of Paris, clock tower, window frame, and the table with
# tea, tangerines and a candle. Every cell is computed on its own; T is the time, LP one turn per loop.

ROOM = '''#version 430
uniform float T, LP, LOOP, HIT, HUSH, LEFT, RIGHT;
uniform sampler2D TREE;
layout(location = 0) out vec4 o;
layout(location = 1) out vec4 glow;
''' + NOISE + PAINT + '''
const int EDGE = 191, WATER = 208;
const vec2 MOON = vec2(135., 322.);
const float DISC = 28.;                  // the grown tree hides it completely
vec3 gl = vec3(0);
float strike() {
    float a = T-HIT;
    return smoothstep(-.005, .045, a)*exp(-max(a-.20, 0.)/.34);
}
// bands meet in a narrow dithered seam, everything else stays flat
vec3 sky(ivec2 c, vec2 p, float b) {
    float v = 6.1*exp(-(p.y-212.)/92.)+2.6*strike()*exp(-max(p.y-216., 0.)/210.)-1.3*HUSH;
    // moon light, in two rings
    float md = length(p-MOON);
    v += 2.1*exp(-max(md-DISC, 0.)/26.)+.5*smoothstep(118., 70., md);      // mist glows round the moon
    // long flat clouds: a straight base, a soft top with a lit edge
    for (int j = 0; j<4; j++) {
        float fj = float(j), base = j == 0 ? 268. : j == 1 ? 309. : j == 2 ? 366. : 421., x = p.x*(j<2 ? .021 : .017)+fj*13.7;
        float body = (vn(vec2(x, fj*5.))-.50)*2., top = base+(j<2 ? 13. : 11.)*body*(.62+.55*vn(vec2(p.x*.075+fj*9., 3.)))+1.6*vn(vec2(p.x*.24, fj));
        if (body>.05 && p.y>base && p.y<top) v += p.y>top-1.6 ? 1.35 : .62;
    }
    int i = int(clamp(floor(v+.5+(b-.5)*.55), 0., 8.));
    int m[9] = int[9](0x080920, 0x0D0F2E, 0x151540, 0x1F1C52, 0x2F2664, 0x483272, 0x6C4078, 0x9C5674, 0xD8885E);
    return hx(m[i]);
}
bool moon(ivec2 c, out vec3 col) {
    vec2 q = vec2(c)+.5-MOON;
    float l = length(q), b = bayer(c);
    if (l>DISC) return false;
    // four flat tones: pale highlands, two depths of sea, a softer rim
    float sea = vn(q*.085+vec2(3.1, 7.4))+.45*vn(q*.21+vec2(9., 2.))-.10*length(q-vec2(9., -8.))/DISC;
    float t = 3.-(sea>.80+.06*b ? 1. : 0.)-(sea>.98+.06*b ? 1. : 0.)-(l>DISC-2.2 ? .8 : 0.)+.35*(q.y/DISC);
    for (int k = 0; k<5; k++) {
        vec2 at = DISC*.82*vec2(h2(vec2(float(k), 3.))*2.-1., h2(vec2(float(k), 8.))*2.-1.)*.8;
        float d = length(q-at), r = 1.6+1.8*h2(vec2(float(k), 5.));
        if (d<r) t = d<r-1. ? 2.2 : 3.2;
    }
    col = five(floor(clamp(t+.5, 0., 4.)), 0xA08CA0, 0xC4ACAE, 0xDCC6B8, 0xF2E2C8, 0xFFF4DA);
    gl += col*.13;
    return true;
}
float fog(vec2 p) {
    vec2 go = .55*vec2(cos(LP), sin(LP));                 // drifts and comes back to the same place
    float n = vn(vec2(p.x*.016, p.y*.050)+go)*.65+vn(vec2(p.x*.041+7., p.y*.11)-go)*.35;
    float low = exp(-pow((p.y-236.)/24., 2.)), veil = .62*exp(-pow((p.y-311.)/11., 2.));
    return max(low, veil)*smoothstep(.30, .74, n);
}
vec3 stars(ivec2 c) {
    ivec2 g = c/11;
    vec2 k = vec2(g);
    if (h2(k+5.)<.80-.25*smoothstep(260., 470., float(c.y))) return vec3(0);
    ivec2 at = ivec2(1.+8.*h2(k+1.), 1.+8.*h2(k+2.)), d = abs(c-g*11-at);
    float r = h2(k+9.);
    if (d == ivec2(0)) return r>.80 ? hx(0xF0E8FF) : r>.4 ? hx(0x7C80C0) : hx(0x45488A);
    if (r>.93 && d.x+d.y == 1) return hx(0x5A5EA0);
    return vec3(0);
}
// soft snow outside: every flake falls a whole number of times per loop
int snow(ivec2 c) {
    int best = 0;                       // 1 far, 2 near, 3 close
    for (int k = 0; k<3; k++) {
        float w = k == 0 ? 12. : k == 1 ? 17. : 29., j0 = floor(float(c.x)/w);
        for (float j = j0-1.; j<j0+2.; j++) for (int n = 0; n<2; n++) {
            vec2 id = vec2(j, float(k*2+n)*7.+3.);
            float turns = float(k+1), y = 480.-mod(290.*(h2(id)+turns*T/LOOP), 290.);
            float x = (j+h2(id+20.))*w+3.*sin(LP*(2.+turns)+y*.045+6.*h2(id+30.));
            ivec2 d = c-ivec2(floor(vec2(x, y)));
            if (d == ivec2(0) || (k == 2 && d.y == 0 && d.x == 1)) best = max(best, k+1);
        }
    }
    return best;
}
float awake(float x, float h) {
    float on = HIT+.08+abs(x-135.)/150.+.15*h, off = 10.+2.5*h;
    return step(on, T)*(1.-step(off, T));
}
int edgeOf(float id, float w, float s) {
    return int(floor((id+.50*(h2(vec2(id, s))-.5))*w));
}
// stone houses of one height, zinc mansards with dormers, chimney pots. 0: on the quay, 1: behind, 2: far away
bool haus(ivec2 c, int k, out vec3 col) {
    float w = k == 0 ? 33. : k == 1 ? 27. : 21., s = float(k)*5.+31., x = float(c.x+k*41+200), id = floor(x/w), fl = strike();
    int X = int(x);
    if (X<edgeOf(id, w, s)) id -= 1.;
    else if (X>=edgeOf(id+1., w, s)) id += 1.;
    int L = edgeOf(id, w, s), wd = edgeOf(id+1., w, s)-L, lx = X-L, m = min(lx, wd-1-lx), y = c.y-WATER;
    float r = h2(vec2(id, s+1.)), r2 = h2(vec2(id, s+2.));
    int wall = (k == 0 ? 17 : k == 1 ? 25 : 32)+int(3.*r), roof = k == 2 ? 4 : 6, up = y-wall;
    // chimney stacks stand on the walls between two houses, a row of clay pots on each
    if (up>=roof-1) {
        int from = r2>.5 ? 1 : wd-7, a = lx-from;
        if (k == 2 || a<0 || a>5 || up>=roof+4) return false;
        if (up == roof+3) { if ((a&1) == 1) return false; col = hx(k == 0 ? 0xB4623E : 0x6E4456); return true; }
        if (up>=roof) { col = up == roof+2 ? hx(k == 0 ? 0xC4CCF6 : 0x7A82C2) : hx(k == 0 ? (a>3 ? 0x7C6070 : 0x503C58) : (a>3 ? 0x4E4068 : 0x3A2E56)); return true; }
    }
    if (up>=roof || (up>=roof-2 && m<1) ) return false;
    int cell = k == 0 ? 5 : k == 1 ? 4 : 3, n = max((wd-3)/cell, 1), at = lx-(wd-n*cell+cell-2)/2, wx = at-(at/cell)*cell;
    bool col_ = at>=0 && at/cell<n && wx<(k == 2 ? 1 : 2);
    float id_ = float(at/cell);
    if (up>=0) {
        // zinc: a snow line on the ridge, a dormer over every second window
        col = up == roof-1 ? hx(k == 0 ? 0xD4DCFF : k == 1 ? 0x8E98D0 : 0x565C98) : hx(k == 0 ? (lx>wd*2/3 ? 0x6C7CB0 : (lx%4) == 0 ? 0x3E4A7C : 0x4C5A90) : k == 1 ? (lx>wd*2/3 ? 0x4A548C : 0x3A4276) : 0x33346A);
        // snow lies on the zinc: thick under the ridge, thin and broken lower down
        float lie = vn(vec2(float(c.x)*.16+float(k)*9., 4.))*3.2+(r2-.5);
        if (up<roof-1 && float(roof-1-up)<lie) col = hx(k == 0 ? (float(roof-up)<lie ? 0xAEB8EE : 0x7C88C4) : k == 1 ? 0x6E78B4 : 0x484E88);
        if (up == 0 && h2(vec2(floor(float(lx)/3.), id))>.45) col = hx(k == 0 ? 0xAEB8EE : k == 1 ? 0x6E78B4 : 0x484E88);
        if (k<2 && up>0 && up<4 && at>=0 && at/cell<n && (at/cell)%2 == 0) {
            bool on = h2(vec2(id_+3., id+s))<.34;
            if (wx<2 && up<3) { col = hx(on ? (k == 0 ? 0xFFC24A : 0xD8923E) : 0x1A1636); if (on) gl += col*.13; }
            else if (up == 3 && wx<2) col = hx(k == 0 ? 0xC4CCF6 : 0x7A82C2);
        }
        if (fl>.25) col = mix(col, hx(0xFFC8A0), up == roof-1 ? .5 : .22);
        return true;
    }
    int floor_ = (wall-1-y)/5, fy = (wall-1-y)%5;                   // counted from the cornice down
    bool ground = y<4;
    bool right = lx>wd*3/4;
    col = hx(k == 0 ? (y<8 ? (right ? 0x9A7470 : 0x7C5C66) : right ? 0x7E646E : 0x5E4A62) : k == 1 ? (right ? 0x54446C : 0x43365E) : 0x2F2856);
    if (up == -1) col = hx(k == 0 ? 0xB09498 : k == 1 ? 0x6A5A80 : 0x443C6C);       // cornice
    else if (lx == 0) col = hx(k == 0 ? 0x3A2C4C : k == 1 ? 0x30284E : 0x28224C);
    else if (ground && k == 0) {
        // shops under short awnings
        int g = lx%9;
        if (y == 3) col = hx(r>.6 ? 0x8E2A34 : r>.3 ? 0x24505A : 0x3A3468);
        else if (g>1 && g<8 && h2(vec2(float(lx/9), id+s))<.55) { col = hx(g == 5 ? 0x5A3230 : y == 2 ? 0xFFD873 : 0xFFB24A); gl += col*.15; }
    } else if (col_ && fy>0 && fy<4 && y>(k == 0 ? 3 : 0)) {
        float q = h2(vec2(id_+id*7., float(floor_)+s)), live = (k == 0 ? .30 : k == 1 ? .24 : .12)*(.55+.9*r2);
        bool on = q<live || (q<live*1.4+.08 && awake(float(c.x), q)>.5);
        col = hx(on ? (q<live*.55 ? 0xFFCE66 : 0xF09A3C) : k == 0 ? 0x1E1838 : k == 1 ? 0x261E46 : 0x241E48);
        if (on) { if (k == 2) col = hx(0xB07048); gl += col*(k == 0 ? .15 : .10); }
    } else if (k<2 && fy == 4 && (floor_ == 0 || floor_ == 2)) col = hx(k == 0 ? ((lx&1) == 0 ? 0x1C1430 : 0x3A2C48) : 0x2C2448);      // iron balcony
    if (fl>.25) col = mix(col, hx(0xE09A70), k == 0 ? .22 : .30);
    return true;
}
// white domes on their hill, half lost in the mist
bool sacre(ivec2 c, out vec3 col) {
    ivec2 d = c-ivec2(222, 250);
    int ax = abs(d.x);
    float hill = -1.5-pow(float(d.x)/15., 2.);
    if (float(d.y)<hill) { col = hx(h2(vec2(c/2)+4.)>.90 ? 0xA87050 : 0x2C2654); return d.y>-20; }
    bool in_ = false;
    float lit = 0.;
    if (d.y<7 && ax<=11) { in_ = true; lit = d.y == 6 ? 3. : d.x>5 ? 2.6 : 1.6; if (d.y<5 && d.y>0 && (ax == 0 || ax == 3 || ax == 6)) lit = .4; }
    float big = d.y<10 ? 5. : 5.4*sqrt(max(1.-pow(float(d.y-10)/11., 2.), 0.));
    if (d.y>=7 && d.y<21 && float(ax)<=big) { in_ = true; lit = (d.x>1 ? 2.8 : d.x<-2 ? 1.2 : 2.)-(d.y<10 && (ax&1) == 1 ? 1.2 : 0.); }
    if (d.y>=21 && d.y<25 && ax<=(d.y<23 ? 1 : 0)) { in_ = true; lit = 2.8; }
    int e = abs(ax-9);
    float small = 2.6*sqrt(max(1.-pow(float(d.y-7)/6., 2.), 0.));
    if (d.y>=7 && d.y<13 && float(e)<=small) { in_ = true; lit = d.x>0 ? 2.6 : 1.6; }
    if (d.y == 13 && e == 0) { in_ = true; lit = 2.6; }
    if (!in_) return false;
    col = five(floor(lit+.5), 0x453C70, 0x665A8C, 0x8A7CA6, 0xB4A6C2, 0xD8CCD8);
    gl += col*.05;
    return true;
}
// lamps along the quay
bool lamp(ivec2 c, out vec3 col) {
    int x = (c.x+7)%27-13, y = c.y-WATER;
    if (y<0 || y>12 || abs(x)>1) return false;
    if (y>8 && y<12) { col = hx(x == 0 ? 0xFFF6D0 : 0xFFC860); gl += col*.40; return true; }
    if (x != 0 && y != 0 && y != 12) return false;
    if (y == 12 && x != 0) return false;
    col = hx(0x140E24);
    return true;
}
bool segment(vec2 d, float an, float len, float w) {
    vec2 u = vec2(sin(an), cos(an));
    return length(d-u*clamp(dot(d, u), 0., len))<w;
}
bool tower(ivec2 c, out vec3 col) {
    ivec2 d = c-ivec2(44, 247);
    int ax = abs(d.x);
    float fl = strike();
    if (d.y>=13) {
        int y = d.y-13;
        if (y<2 && ax<=14) { col = hx(y == 1 ? 0xC4CCF6 : 0x4A3558); return true; }
        // the zinc dome of a railway clock tower, with a lantern
        if (y>=2 && y<14 && float(ax)<=11.5*pow(1.-pow(float(y-2)/12.5, 1.7), .62)) {
            col = hx(d.x<-6 ? 0x353A72 : d.x<0 ? 0x4C5A90 : d.x<6 ? 0x6C7CB0 : 0x9AA6DA);
            if (y>3 && y<8 && ax<=1) { col = hx(y == 7 ? 0xC4CCF6 : 0xFFC24A); if (y<7) gl += col*.14; }
            return true;
        }
        if (y>=13 && y<18 && ax<=2) { bool gap = ax == 1 && y>13 && y<17; col = hx(gap ? 0xFFD873 : y == 17 ? 0xC4CCF6 : 0x4C5A90); if (gap) gl += col*.2; return true; }
        if (y>=18 && y<24 && ax == 0) { col = hx(0xFFC24A); return true; }
        return false;
    }
    if (ax>12 || c.y<198) return false;
    col = hx(d.x<-6 ? 0x3E3050 : d.x<5 ? 0x5E4A62 : 0x86707A);
    if ((d.y+40)%5 == 0) col *= .82;
    if (d.y == -13 || d.y == -12) col = hx(d.y == -12 ? 0x8088C8 : 0x5A3E66);
    for (int i = -1; i<2; i++) if (abs(d.x-i*6)<=1 && d.y<=-17 && d.y>=-25 && !(d.y == -17 && d.x != i*6)) {
        col = hx(d.y>-20 ? 0xE8802C : 0xFFC24A);
        gl += col*.16;
    }
    vec2 q = vec2(d);
    float l = length(q), a = T-HIT, x = clamp(T/HIT, 0., 1.);
    if (l<11.6) col = hx(l<10.4 ? 0xFFE9B0 : 0xB4702C);
    if (l<10.4) {
        if (d.x+d.y<-7) col = hx(0xF2C880);
        if (d.x+d.y<-11) col = hx(0xD8A062);
        for (int i = 0; i<12; i++) {
            float an = float(i)*.5235988;
            if (d == ivec2(round(9.*vec2(sin(an), cos(an)))) || (i%3 == 0 && d == ivec2(round(8.*vec2(sin(an), cos(an)))))) col = hx(i%3 == 0 ? 0x4A1A34 : 0xB4702C);
        }
        // five to twelve, then midnight; on the way back the clock turns to its first minute again
        float back = smoothstep(9.6, 14.2, T), mn = a<0. ? -.5236*(1.-x*x*(1.6-.6*x)) : -.5236*back;
        mn = round(mn/.1047)*.1047;
        if (segment(q, mn/12.-.02, 4.6, .80) || segment(q, mn, 8.2, .58)) col = hx(0x3A1030);
        if (l<1.1) col = hx(0xC83A2C);
        gl += col*(.16+.9*(a>0. ? exp(-a/.6) : 0.));
    }
    if (l>=11.6 && fl>.25) col = mix(col, hx(0xF09A60), .28);
    return true;
}
float bowl(float y) {
    float t = 1.-clamp((y-.025)/.385, 0., 1.);
    return .098+.150*sqrt(1.-t*t*t*.98);
}
vec3 cupTone(float t, bool blue) {
    return blue ? five(t, 0x1A1A44, 0x343E7C, 0x5E72B4, 0x9CB4E4, 0xEAF2FF) : five(t, 0x2C1436, 0x5E2A50, 0x9C4A62, 0xDE8A80, 0xFFDCBC);
}
float lampNow() {
    return 1.35*max(LEFT, RIGHT)+1.2*strike()-1.0*HUSH;
}
// lit from inside. Behind the tree it is narrower than the grown boughs at every height, so the tree takes its place
bool eiffel(ivec2 c, out vec3 col) {
    float h = (float(c.y)-216.)/176., x = abs(float(c.x)+.5-135.);
    int X = int(x), Y = c.y-216;
    if (h<0. || h>1.) return false;
    float w = h>.945 ? .6 : 47.*exp(-4.6*h)+1.1+1.2*step(h, .90);
    bool deck = (abs(h-.21)<.017 && x<w+2.5) || (abs(h-.43)<.012 && x<w+2.) || (abs(h-.90)<.012 && x<w+1.6);
    if (x>w && !deck) return false;
    float leg = h<.21 ? w*.40+1. : h<.43 ? w*.46+.6 : 99., in_ = w-leg;
    // the round arch between the feet
    float span_ = 47.*exp(-4.6*.06)*.60, rise = .185-.13*(1.-sqrt(max(1.-pow(x/span_, 2.), 0.)));
    bool arch = h<.195 && x<span_ && abs(h-rise)<.011;
    if (!deck && x<in_ && !arch) return false;
    bool edge = x>w-1.3 || abs(x-in_)<.8, web = (X+Y)%6 == 0 || (X-Y+600)%6 == 0;
    float t = (deck ? (fract(h*88.)<.5 ? 3.3 : 2.7) : arch ? 2.8 : edge ? 2.6 : web ? 2.0 : .55)-.9*h+.35*float(c.x>135)+.5*strike();
    col = five(floor(clamp(t+.5, 0., 4.)), 0x4A2640, 0x8A4634, 0xCE7A30, 0xFFBE4A, 0xFFE9A0);
    gl += col*.11;
    // a few slow glints: at midnight, and again when the tree has given its light back
    float glint = max(step(HIT, T)*(1.-smoothstep(9.2, 9.8, T)), smoothstep(12.6, 13.2, T)*(1.-smoothstep(14.2, 15.0, T)));
    float r = h2(vec2(c)+3.), ph = fract(T*1.6+h2(vec2(c)+9.));
    if (glint>0. && r>.93 && ph<.30*glint) { col = hx(ph<.20*glint ? 0xFFFFF0 : 0xFFE9A0); gl += col*.4; }
    return true;
}
bool cup(ivec2 c, ivec2 at, float k, float side, bool blue, out vec3 col) {
    vec2 d = vec2(c-at)/k;
    float lamp = lampNow(), y = d.y, r = bowl(y);
    vec2 e = vec2(d.x/.345, (y-.034)/.048);
    bool hit = false;
    if (dot(e, e)<1.) { col = cupTone(floor(1.1+lamp+(d.x>.1 ? 1. : 0.)+(e.y>.2 ? .7 : -.6)), blue); hit = true; }
    vec2 h = vec2((d.x-side*.262)*1.10, (y-.240)*.92);
    float hl = length(h);
    if (abs(hl-.088)<.027) { col = cupTone(floor(.6+lamp+(h.y>.02 ? 1. : 0.)+(side>0. ? .6 : 0.)), blue); hit = true; }
    if (y>.04 && y<.41 && abs(d.x)<r) {
        float t = d.x/r;
        col = cupTone(floor(.75+lamp*(.7+.6*t)+1.5*smoothstep(-.5, .95, t)-.8*smoothstep(.24, .06, y)), blue);
        // a golden band and one soft window of light
        if (abs(y-.335)<.012) col = hx(lamp+t>.9 ? 0xFFC24A : lamp+t>.0 ? 0xC87A30 : 0x7A4428);
        if (t>.50 && t<.70 && y>.15 && y<.29) col = cupTone(4., blue);
        hit = true;
    }
    vec2 m = vec2(d.x/.252, (y-.41)/.040);
    if (dot(m, m)<1.) {
        col = m.y<-.25 || abs(m.x)>.88 ? cupTone(3.+step(.3, lamp), blue) : hx(m.y>.45 ? 0x5A2418 : m.x>.1 && m.x<.5 ? 0xC8743A : 0x8A3E20);
        hit = true;
    }
    return hit;
}
vec3 peel(float t) {
    return five(t, 0x6E1E24, 0xB8401C, 0xEE741C, 0xFFA83C, 0xFFE2A0);
}
bool fruit(ivec2 c, vec2 at, float r, bool leaf, out vec3 col) {
    vec2 q = vec2(c)+.5-at-vec2(0, r*.90);
    q.y *= 1.10;
    if (leaf) {
        vec2 l = q-vec2(2.4, r+1.2);
        float a = l.x*.92+l.y*.38, b = -l.x*.38+l.y*.92;
        if (abs(a)<4.4 && abs(b)<1.7*(1.-a*a/20.)) { col = hx(b>0. ? 0x58A83E : 0x1E6A42); return true; }
        if (abs(q.x)<.9 && q.y>r-1.2 && q.y<r+1.6) { col = hx(0x3A5030); return true; }
    }
    float l = length(q);
    if (l>r) return false;
    vec3 n = vec3(q, sqrt(max(r*r-l*l, 0.)))/r;
    float t = 1.0+.9*lampNow()+1.9*(dot(n, normalize(vec3(-.55, .62, .55)))-.45);
    // the candle on the other side leaves a warm rim
    t += .9*smoothstep(.62, .95, n.x)*step(-.45, n.y);
    col = peel(floor(t+.5));
    if (length(q-vec2(-r*.34, r*.42))<1.2) col = peel(4.);
    if (h2(vec2(c)+at)>.90 && t>1.) col = peel(floor(t+.5)-1.);
    return true;
}
bool wedge(ivec2 c, vec2 at, out vec3 col) {
    vec2 q = vec2(c)+.5-at;
    float l = length(q);
    if (q.y<0. || l>5.4) return false;
    float an = atan(q.y, q.x);
    col = l>4.3 ? hx(0xEE741C) : abs(fract(an*1.6)-.5)>.40 ? hx(0xFFE2A0) : hx(0xFFA83C);
    if (q.y<1.) col = hx(0xFFD08A);
    return true;
}
bool candle(ivec2 c, ivec2 at, out vec3 col) {
    ivec2 d = c-at;
    int ax = abs(d.x);
    if (d.y>=0 && d.y<3 && ax<=(d.y == 0 ? 6 : d.y == 1 ? 8 : 7)) { col = hx(d.y == 0 ? 0x5A2E24 : d.x>-3 && d.x<2 ? 0xFFD070 : d.y == 2 ? 0xC8803A : 0x8E5028); return true; }
    if (d.y>=3 && d.y<19 && ax<=2) {
        col = hx(d.y>15 ? (ax<2 ? 0xFFF0C0 : 0xFFC878) : d.x<0 ? 0xE8C8B0 : d.x<2 ? 0xC89A98 : 0x8A5E7C);
        if (d.x == 2 && d.y>9) col = hx(0xE8C8B0);          // a drop of wax
        return true;
    }
    if (d.x == 0 && d.y>=19 && d.y<21) { col = hx(0x3A1A20); return true; }
    // a flame that leans a little, pose by pose
    float u = float(d.y-20)/9.;
    if (u>=0. && u<1.) {
        float lean = u*u*(1.5*sin(LP*9.)+.8*sin(LP*23.)), w = 2.5*sin(3.14159*pow(1.-u, 1.4))*(1.-.25*u)+.3, x = abs(float(d.x)-lean);
        if (x<w) {
            col = hx(u<.16 ? 0x5A6CE0 : x<w*.45 && u<.62 ? 0xFFFBE4 : x<w*.8 ? 0xFFDC6A : 0xFF9A2C);
            gl += col*.85;
            return true;
        }
    }
    return false;
}
// everything that stands on the table, from back to front; y0 is where it touches the wood
const int THINGS = 6;
int foot(int n) {
    return int[6](191, 185, 186, 184, 181, 185)[n];
}
bool thing(int n, ivec2 c, out vec3 col) {
    if (n == 0) return cup(c, ivec2(91, 191), 42., 1., true, col);
    if (n == 1) return cup(c, ivec2(54, 185), 49., -1., false, col);
    if (n == 2) return fruit(c, vec2(200., 186.), 8.6, true, col);
    if (n == 3) return fruit(c, vec2(184., 184.), 7.6, false, col);
    if (n == 4) return wedge(c, vec2(173., 181.), col);
    return candle(c, ivec2(236, 185), col);
}
// two ribbons that rise, curl and thin out
float steam(vec2 q, float seed) {
    if (q.y<0. || q.y>1.) return 0.;
    float s = 0.;
    for (int j = 0; j<2; j++) {
        float fj = float(j), x = q.x+.05-.10*fj-(.05+.15*q.y)*sin(q.y*(6.2+.8*fj)-LP*4.+seed+fj*.9), w = (fj<.5 ? .085 : .060)*(1.-.35*q.y);
        s = max(s, smoothstep(w, w*.3, abs(x))*(1.05-q.y*(1.+.25*fj))*smoothstep(0., .10, q.y));
    }
    return s;
}
// the tree, lit by its bulbs, by the star and by the light that winds round it
bool fir(ivec2 c, out vec3 col) {
    vec4 q = texelFetch(TREE, c, 0);
    if (q.x<.5) return false;
    int i = int(q.x+.5)-1, kind = int(q.y+.5), ramp = i/5;
    float t = float(i-ramp*5), fl = strike();
    float w = q.w*(1.-.6*HUSH), b = bayer(c), fresh = q.z;
    float star_ = T>=HIT ? 1.-smoothstep(9.70, 9.95, T) : 0.;
    float swell = exp(-pow((T-9.60)/.30, 2.)), beat_ = star_*(.75+.25*sin(LP*8.)+1.3*swell);
    // light of the star runs down over the boughs
    float down = star_*exp(-length(vec2(c)-vec2(135., 418.))/52.)*(1.1+1.4*fl+.9*swell);
    if (kind == 1) {
        float lamp = 1.6*fresh+1.9*w+1.5*down+.9*fl-.9*HUSH+.9*max(LEFT, RIGHT)*exp(-pow((float(c.y)-300.)/80., 2.))*.5;
        t += floor(lamp+.75*b);
        col = five(clamp(t, 0., 4.), 0x0A1430, 0x0F2A3E, 0x1A4A48, 0x3C7454, 0x94B476);
        if (ramp == 6) col = five(clamp(t, 0., 4.), 0x2C3A78, 0x5468B0, 0x8CA2DC, 0xC4D4F8, 0xF4F8FF);
        else if (lamp>1.5+.5*b) col = five(clamp(t-1., 0., 4.), 0x1A4A48, 0x4A6A3C, 0x8E8A3A, 0xD8B04C, 0xFFE08A);
    } else if (kind == 2) {
        col = q.w>1.35+.3*b || fl>.35 ? hx(0xFFF6DC) : pal(float(i));
        gl += col*(1.0+.9*q.w+.9*fl)*(1.-.6*HUSH);
    } else if (kind == 7) {
        col = hx(fl>.3 ? 0xFFE08A : w>1.30+.3*b ? 0xE89A3C : w>.75+.3*b ? 0xB06A30 : 0x74482C);
        gl += col*.12*w;
    } else if (kind == 4) {
        col = star_>b*.9 ? pal(float(ramp*5)+min(t+1., 4.)) : pal(25.+t*.6);
        if (star_>b*.9) gl += col*(.55*beat_+1.1*fl);
        else col *= .55;
    } else {
        t += floor(2.2*fresh+1.1*w+.7*down+.8*fl-.7*HUSH+.5*b);
        col = pal(float(ramp*5)+clamp(t, 0., 4.));
        if (kind == 6) {
            float heat = T>12.7 ? .85*smoothstep(12.8, 13.25, T) : T<2. ? .85*(1.-smoothstep(.2, 1.4, T)) : 0.;
            if (heat>b*.8+.1) { col = hx(heat>.7 ? 0xFFE98A : 0xFF9A2C); gl += col*.6*heat; }
        }
    }
    return true;
}
void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    vec2 p = vec2(c)+.5;
    float b = bayer(c), fl = strike();
    int bx = min(c.x, 269-c.x);
    float near_ = 1.;
    vec3 col = vec3(0), k3;
    float side = c.x<135 ? LEFT : RIGHT;
    if (c.y>=EDGE) {
        col = sky(c, p, b);
        if (c.y>262) {
            vec3 s = stars(c);
            if (s != vec3(0) && fl<.3 && length(p-MOON)>DISC+9.) col = s;
            if (moon(c, k3)) col = k3;
        }
        bool built = false;
        if (c.y>=WATER) {
            built = lamp(c, k3) || haus(c, 0, k3) || tower(c, k3) || eiffel(c, k3);
            if (!built) { gl = vec3(0); built = haus(c, 1, k3) || sacre(c, k3) || haus(c, 2, k3); }
            if (built) col = k3;
        } else {
            // river: lamps of the quay drawn out into dashes, every row swaying on its own
            float row = float(WATER-1-c.y), go = round(2.4*sin(row*2.1+LP*5.));
            float n = h2(vec2(floor((p.x+go)/3.), 3.)), cut = h2(vec2(floor((p.x+go)/4.), row));
            col = hx(row<1. ? 0x5A3A5C : fl>.3 ? 0x6A4468 : 0x15143A);
            if (n>.60 && cut>.30+.05*row) { col = hx(n>.86 ? 0xFFC24A : 0xA85A34); gl += col*.08; }
            else if (cut>.86) col = hx(0x2C2860);
            // the clock draws its own path on the water
            float cl = abs(p.x-44.+go*.5);
            if (cl<6.-row*.2 && cut>.30) { col = hx(cut>.6 ? 0xFFDC90 : 0xC88848); gl += col*.08; }
        }
        // mist lies over the river and the far roofs and drifts across the foot of the moon
        float mist = fog(p);
        if (mist>b*.95+.04) col = mix(col, hx(length(p-MOON)<DISC ? 0xB49CB4 : p.y>300. ? 0x352C68 : 0x5A4886), length(p-MOON)<DISC ? .55 : built ? .38 : .50);
        int f = snow(c);
        if (f>0) col = hx(f == 1 ? 0x5A5E9C : f == 2 ? 0x9AA2DC : 0xE4EAFF);
        // snow on the ledge
        int ledge = 198+int(2.*vn(vec2(p.x*.05, 2.)))+(bx<26 ? (26-bx)/7 : 0);
        if (c.y<=ledge) col = hx(c.y == ledge ? (fl>.3 ? 0xFFE8D0 : 0xD4DAFF) : c.y>ledge-2 ? 0x8890CC : 0x565A9A);
        // frame
        if (bx<11 || c.y<196) {
            gl = vec3(0);
            near_ = 0.;
            bool sill = c.y<196;
            float grain = h2(sill ? vec2(floor(p.x/14.+h2(vec2(c.y, 1.))*9.), p.y) : vec2(p.x, floor(p.y/17.+h2(vec2(p.x, 1.))*9.)));
            int d = sill ? (c.y == 195 ? 3 : c.y == 191 ? 0 : 1) : bx<5 ? 1 : bx == 5 ? 0 : bx<9 ? 2 : bx == 9 ? 1 : 3;
            float t = float(d)+(grain>.80 ? -1. : 0.)+1.2*fl-1.*HUSH;
            col = five(floor(clamp(t, 0., 4.)+.5), 0x120818, 0x261226, 0x3E1E32, 0x603042, 0x98525A);
            // light of the tree on the wood
            float hgt = exp(-pow((p.y-322.)/105., 2.)), near = bx == 10 ? 1. : bx == 9 ? .55 : bx>5 ? .30 : 0.;
            if (sill) { hgt = exp(-pow((p.x-135.)/70., 2.)); near = c.y == 195 ? 1. : .3; side = p.x<145. ? LEFT : RIGHT; }
            float l = side*hgt*near*4.6;
            if (l>b*.9+.35) {
                int i = int(min(l+b, 4.));
                col = hx(i<2 ? 0x5A2E40 : i<3 ? 0x9A5C50 : i<4 ? 0xE0A070 : 0xFFE0B0);
                gl += col*.18*near;
            }
        }
    } else {
        // table: long planks, flat steps of light, a few drawn lines of grain
        float dy = float(EDGE-c.y), seam = c.y == 172 || c.y == 147 || c.y == 112 || c.y == 66 ? 1. : 0.;
        float plank = float(c.y>172)+2.*float(c.y>147)+3.*float(c.y>112), t = 3.25*exp(-dy/50.)+.35*(h2(vec2(plank, 8.))-.5)+1.4*fl*exp(-dy/70.)-1.0*HUSH*exp(-dy/70.);
        float len = 9.+17.*h2(vec2(p.y, 4.)), grain = h2(vec2(floor((p.x+40.*h2(vec2(p.y, 5.)))/len), p.y));
        if (grain>.86) t -= .75;
        else if (grain<.07) t += .45;
        // candle light on the wood
        vec2 cq = (p-vec2(236., 184.))/vec2(46., 13.);
        t += 1.5*exp(-dot(cq, cq))+.05*sin(LP*9.)*exp(-dot(cq, cq));
        t -= seam*.9;
        col = five(floor(clamp(t+.5+(b-.5)*.45, 0., 4.)), 0x0B0716, 0x1C0D20, 0x381830, 0x64293A, 0xA85444);
        if (c.y == EDGE-1) col = hx(fl>.3 ? 0xFFC890 : 0xB06050);
        // the tree throws a pool of light
        vec2 pq = (p-vec2(135., 183.))/vec2(66., 15.);
        float side_ = smoothstep(-.35, .45, pq.x+.10*(b-.5)), pool = 5.4*exp(-dot(pq, pq)*1.1)*mix(LEFT, RIGHT, side_)-(grain>.86 ? .6 : 0.);
        int warm = int(floor(pool+(b-.5)*.5));
        if (warm>0) col = hx(warm<2 ? 0x5A2C34 : warm<3 ? 0x96543C : 0xE09A58);
        // soft contact shadows, then short reflections in the varnish
        for (int i = 0; i<THINGS; i++) {
            int f = foot(i);
            vec2 e = (p-(i == 0 ? vec2(88., 191.) : i == 1 ? vec2(51., 185.) : i == 2 ? vec2(203., 186.) : i == 3 ? vec2(187., 184.) : i == 4 ? vec2(175., 181.) : vec2(236., 185.)))/(i<2 ? vec2(20., 4.) : i == 4 ? vec2(6., 1.5) : vec2(10., 2.6));
            if (dot(e, e)<1.) col = hx(0x14081C);
        }
        vec2 e1 = (p-vec2(114., 182.))/vec2(13., 2.6), e2 = (p-vec2(158.5, 181.))/vec2(14., 2.8), e3 = (p-vec2(136., 186.))/vec2(19., 3.);
        if (min(dot(e1, e1), min(dot(e2, e2), dot(e3, e3)))<1.) col = hx(0x14081C);
        vec3 keep = gl;
        for (int i = 0; i<THINGS; i++) {
            int m = 2*foot(i)-1-c.y;
            if (c.y<foot(i) && foot(i)-c.y<(i == 5 ? 30 : 17) && (c.y&1) == 0 && thing(i, ivec2(c.x+int(round(sin(p.y*1.7+LP*2.)*.7)), m), k3))
                col = max(col, k3*.20*(1.-float(foot(i)-c.y)/(i == 5 ? 34. : 19.)));
        }
        gl = keep;
    }
    vec3 q;
    for (int i = 0; i<THINGS; i++) {
        vec3 keep = gl;
        gl = vec3(0);
        if (thing(i, c, q)) col = q;
        else gl = keep;
    }
    vec3 keep2 = gl;
    gl = vec3(0);
    if (fir(c, q)) { col = q; near_ = 1.; }
    else gl = keep2;
    float s1 = steam((p-vec2(54., 207.))/vec2(26., 36.), 1.), s2 = steam((p-vec2(91., 210.))/vec2(23., 31.), 4.), st = max(s1, s2);
    if (st>.30+.30*(b-.5)) col = mix(col, hx(0xCFC2E8), st>.62 ? .42 : .22);
    o = vec4(col, near_);
    glow = vec4(gl, 1);
}
'''

# ---- fireworks: grains of light behind the window

VIEW = '''
uniform vec3 EYE, CW, CU, CV;
uniform float T, ASP, TF, SHY;
uniform sampler2D TREE;
void put(vec3 P, float size, out float z) {
    vec3 d = P-EYE;
    z = dot(d, CW);
    gl_Position = z<.3 ? vec4(9.) : vec4(dot(d, CU)/z/(ASP*TF), dot(d, CV)/z/TF+SHY, z/20.-1., 1);
    gl_PointSize = size;
}
// 0 where the tree stands in front of a grain
float open() {
    return texture(TREE, clamp(gl_Position.xy*.5+.5, 0., 1.)).x<.5 ? 1. : 0.;
}
'''

GRAIN = '''#version 430
in vec3 col;
out vec4 o;
void main() {
    vec2 p = (gl_PointCoord-.5)*5.;
    o = vec4(col*exp(-dot(p, p)/1.1)*.04, 0.);
}
'''

BLOOM_AT, BLOOM_R = (0., 4.79, 0.), 2.62        # the golden willow opens behind the star


def make_willow(stars=480, each=1000):
    """direction angles, length, place on the trail + 4 randoms + (lifetime, weight)"""
    g, out = np.random.default_rng(5), []
    for i in range(stars):
        th, phi = math.acos(1 - 1.55 * (i + .5) / stars) + g.normal(0, .07), i * 2.39996323 + g.normal(0, .22)
        if math.cos(phi) < -.05:                # it hangs behind the tree, never before it
            phi = math.pi - phi
        length = BLOOM_R * (1.12 - .74 * g.random() ** 1.25)
        weight = 1.14 * length * (.25 + 1.5 * g.random() ** 1.6)
        out.append(np.column_stack([np.tile((phi, th, length), (each, 1)), g.random(each) ** .85, g.random((each, 4)),
                                    np.tile((g.random(), weight), (each, 1))]))
    return np.concatenate(out).astype("f4")


WILLOW = '''#version 430
in vec4 a;
in vec4 b;
in vec2 c;
out vec3 col;
uniform float DROP, FLARE;
uniform vec3 AT;
''' + VIEW + '''
void main() {
    float s = a.w, age = T-DROP, z;
    // burning stars that droop; s is the moment a grain left its star
    float life = min(age, 5.2*(.50+.50*c.x)), t1 = life*s, e = (1.-exp(-6.*t1))/6.;
    vec3 v = vec3(-sin(a.x)*sin(a.y), cos(a.y), -cos(a.x)*sin(a.y));
    v.y *= mix(1.05, v.y>0. ? .40 : .72, 1.-exp(-3.6*t1));
    vec3 P = AT+v*a.z*6.*e-vec3(0, 1, 0)*.71*(t1-e);
    float since = age-t1, reach = 1.-exp(-6.*age), head = exp(-(1.-s)*life/.07);
    P += (b.xyz-.5)*(.006+.016*since*b.w);
    vec3 L = mix(vec3(1., .42, .08), vec3(1., .64, .22), b.x)*(.38+.70*exp(-since/2.2)*(.35+.9*b.y)+1.6*pow(b.z, 30.));
    L = mix(L, vec3(1., .47, .10)*(.35+.9*b.y*b.y), .85*exp(-age/.30))+vec3(1., .80, .48)*head*1.5;
    // the flash follows the size of the ball, so the core stays a star and never a disc
    L *= smoothstep(-.012, .04, age)*mix(.010, 1., pow(reach, 2.6))*(1.+1.6*exp(-pow(age/.75, 2.)));
    L *= mix(1., .22+.78*smoothstep(0., .45, s), smoothstep(.0, .5, reach))*(1.-.30*smoothstep(3.6, 6., age));
    L *= (1.-smoothstep(2.5, 4.5, age))*mix(1., .42, smoothstep(1.1, 2.8, age));
    put(P, 2.5, z);
    if (P.y<0.) gl_Position = vec4(9.);
    col = L*c.y*open()*(1.+FLARE)*80./(z*z);
}
'''

# plain fireworks far behind the town: burst time, place, radius, color
FAR = (
    (DROP + .02, (-4.3, 5.9, -9.), 2.5, (1.0, .30, .10)), (DROP + .16, (4.4, 6.9, -10.), 2.7, (.34, .26, 1.0)),
    (DROP + .34, (-3.0, 8.9, -12.), 2.4, (1.0, .62, .26)), (DROP + .50, (5.0, 3.7, -9.), 1.8, (1.0, .14, .24)),
    (DROP + .72, (-5.3, 3.3, -11.), 1.9, (.30, .55, 1.0)), (DROP + .96, (1.7, 9.8, -12.), 2.5, (1.0, .44, .14)),
    (DROP + 1.55, (-5.2, 6.9, -12.), 1.9, (.72, .24, .95)),
    (DROP + 2.75, (-4.5, 4.6, -11.), 1.7, (1.0, .24, .20)), (DROP + 3.2, (4.7, 7.6, -13.), 1.8, (.36, .50, 1.0)),
)


def make_far():
    """(shell, trail position, direction angles) + 4 randoms"""
    g, out = np.random.default_rng(31), []
    for i in range(len(FAR)):
        stars = 130
        k = np.repeat(np.arange(stars), 150)
        n = len(k)
        th = np.arccos(1 - 2 * (k + .5) / stars) + g.normal(0, .05, stars)[k]
        out.append(np.column_stack([np.full(n, i), g.random(n) ** .7, th, k * 2.39996 + g.normal(0, .05, stars)[k],
                                    g.random(n), g.random(stars)[k], g.random(stars)[k], g.random(n)]))
    return np.concatenate(out).astype("f4")


FAR_VS = '''#version 430
in vec4 a;
in vec4 b;
uniform vec4 F0[9], F1[9];
out vec3 col;
''' + VIEW + '''
void main() {
    int i = int(a.x);
    float age = T-F0[i].w, R = F1[i].w*(.84+.22*b.y);
    gl_Position = vec4(9.);
    gl_PointSize = 0.;
    col = vec3(0);
    float life = 1.7+.7*b.z;
    if (age<0. || age>life+.7) return;
    // every grain was left behind by its star at the moment t1 and sinks slowly since then
    float t1 = min(age, life)*mix(1.-.50*smoothstep(0., .8, age), 1., a.y), since = age-t1;
    float e = log(1.+8.*min(t1/2.0, 1.))/log(9.);
    vec3 v = vec3(sin(a.z)*cos(a.w), cos(a.z), sin(a.z)*sin(a.w));
    vec3 P = F0[i].xyz+v*R*e-vec3(0, 1, 0)*(.20*t1*t1+.16*since)+(vec3(b.x, b.w, fract(b.x*7.))-.5)*(.006+.045*since);
    // the sky is far away: it follows the camera like the town does
    float turn = -.90*atan(-CW.x, -CW.z);
    P.xz = EYE.xz+mat2(cos(turn), sin(turn), -sin(turn), cos(turn))*(P.xz-EYE.xz);
    float hot = exp(-since/.05), white = exp(-age/.07);
    vec3 c = mix(F1[i].rgb, vec3(1., .55, .20), .55*smoothstep(.3*life, life, t1));
    vec3 L = mix(c, vec3(1., .88, .70), white)*(.30*exp(-since/.45)*(.4+b.x)+3.2*hot)*(1.+5.*white);
    // the light is spread over the size of the ball: a small ball is a spark, not a white disc
    L *= mix(.015, 1., pow(smoothstep(.0, .95, e), 2.2));
    L *= 1.-smoothstep(life-.7, life+.5, age);
    float z;
    put(P, 2.75, z);
    // the window opening
    vec2 px = (gl_Position.xy*.5+.5)*vec2(1080., 1920.);
    float in_ = smoothstep(46., 58., px.x)*smoothstep(1034., 1022., px.x)*smoothstep(5., 9., abs(px.y-1806.));
    col = L*in_*1.15*open();
}
'''

# ---- from light to cells

LED = '''#version 430
uniform sampler2D S;
out vec4 o;
void main() {
    o = vec4(texelFetch(S, ivec2(gl_FragCoord.xy)/2, 0).r*vec3(1., .72, .34), 0.);
}
'''

CELLS = '''#version 430
uniform sampler2D LIGHT, BACK, SHINE, TREE;
uniform vec3 STAR[2];
layout(location = 0) out vec4 o;
layout(location = 1) out vec4 glow;
''' + PAINT + '''
vec3 ramp(int i, int hue) {
    if (hue == 0) return hx(i<=1 ? 0x4A1640 : i == 2 ? 0x96342A : i == 3 ? 0xE2701C : i == 4 ? 0xFFB22C : i == 5 ? 0xFFE676 : 0xFFFBE4);
    if (hue == 1) return hx(i<=1 ? 0x3A0B4A : i == 2 ? 0x86104E : i == 3 ? 0xD81E4A : i == 4 ? 0xFF5260 : i == 5 ? 0xFFA89A : 0xFFF4EC);
    if (hue == 2) return hx(i<=1 ? 0x24104E : i == 2 ? 0x4E1C90 : i == 3 ? 0x8A36DC : i == 4 ? 0xC46CFF : i == 5 ? 0xE8B8FF : 0xFFF6FF);
    return hx(i<=1 ? 0x101A50 : i == 2 ? 0x1E3C98 : i == 3 ? 0x3A78E0 : i == 4 ? 0x6EB4FF : i == 5 ? 0xB8E4FF : 0xF8FFFF);
}
// light becomes six flat steps of color on top of the room
void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    vec4 back = texelFetch(BACK, c, 0);
    vec3 k = back.rgb, gl = texelFetch(SHINE, c, 0).rgb, p = vec3(0);
    for (int i = 0; i<4; i++) p += texelFetch(LIGHT, c*2+ivec2(i&1, i>>1), 0).rgb*.25;
    if (back.a<.5) p = vec3(0);                       // the frame stands on our side of the glass
    float e = max(p.r, max(p.g, p.b)), l = e>.055*.35 ? floor(1.05*log2(e/.055)+1.+.95*bayer(c)) : 0.;
    int hue = 0;
    vec3 u = p/max(e, 1e-5);
    if (u.b>.98 && u.r<.62 && u.g>.42*u.b+.06) hue = 3;
    else if (u.b>.70 && u.g<.80) hue = 2;
    else if (u.r>.9 && u.g<.60 && u.b>u.g*.62) hue = 1;
    // four-armed stars: where the firework opens, and at the head of the running light
    for (int i = 0; i<2; i++) {
        if (STAR[i].z<.5) continue;
        ivec2 d = abs(c-ivec2(STAR[i].xy));
        int L = int(STAR[i].z), mn = min(d.x, d.y), mx = max(d.x, d.y);
        float s = mx<=1 ? 6. : mn == 0 && mx<=L ? (mx<=L/2 ? 6. : mx<L ? 5. : 4.) : mn == 1 && mx<=L/4+1 ? 5. : d.x == d.y && mx<=L/3 ? 4. : 0.;
        if (s>l) { l = s; hue = 0; }
    }
    l = clamp(l, 0., 6.);
    if (l>=1.) {
        vec3 f = ramp(int(l), hue);
        k = l>=3. ? f : max(k, f);
        gl = max(gl, f*(l>=5. ? .50 : l>=4. ? .30 : l>=3. ? .12 : .02));
    }
    o = vec4(k, l>=3. || texelFetch(TREE, c, 0).x>.5 ? 1. : 0.);      // what the table may mirror
    glow = vec4(gl, 1);
}
'''

MIRROR = '''#version 430
uniform sampler2D S, SHINE;
uniform float LP;
layout(location = 0) out vec4 o;
layout(location = 1) out vec4 glow;
// the varnish mirrors the tree and the light, row by row, weaker with distance
void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    const int foot = 186;
    o = texelFetch(S, c, 0);
    glow = texelFetch(SHINE, c, 0);
    if (c.y>=foot) return;
    int dy = foot-1-c.y, sh = int(round(1.6*sin(float(c.y)*1.9+LP*3.)*smoothstep(4., 60., float(dy))));
    vec4 r = texelFetch(S, ivec2(clamp(c.x+sh, 0, 269), min(foot+dy, 479)), 0);
    float a = max(.27-.0010*float(dy), 0.)*(((c.y/2)&1) == 0 ? 1. : .55);
    if (r.a>.5) o.rgb = max(o.rgb, r.rgb*a);
}
'''

FINAL = '''#version 430
in vec2 uv;
uniform sampler2D S, B;
uniform ivec2 SHAKE;
uniform float BLOOM;
out vec4 o;
void main() {
    ivec2 c = clamp(ivec2(gl_FragCoord.xy)/4+SHAKE, ivec2(0), ivec2(269, 479));
    vec3 k = texelFetch(S, c, 0).rgb+texture(B, uv).rgb*BLOOM;
    vec2 v = uv-.5;
    k *= 1.-.45*dot(v, v);
    o = vec4(pow(clamp(k, 0., 1.), vec3(1./2.2)), 1);
}
'''


# ---- scene

class Scene:
    def __init__(self):
        c = self.ctx = moderngl.create_standalone_context(require=430)
        self.gpu = c.info["GL_RENDERER"]
        self.tree = Tree()

        def full(fs):
            p = c.program(vertex_shader=QUAD, fragment_shader=fs)
            return p, c.vertex_array(p, [])

        def grains(vs, x, *layout):
            p = c.program(vertex_shader=vs, fragment_shader=GRAIN)
            return p, c.vertex_array(p, [(c.buffer(x.tobytes()), *layout)])
        self.room, self.led, self.cells, self.mirror, self.down, self.up, self.final = map(full, (ROOM, LED, CELLS, MIRROR, DOWN, UP, FINAL))
        self.willow = grains(WILLOW, make_willow(), "4f 4f 2f", "a", "b", "c")
        self.far = grains(FAR_VS, make_far(), "4f 4f", "a", "b")
        self.far[0]["F0"].write(np.array([(*p, tb) for tb, p, _, _ in FAR], "f4").tobytes())
        self.far[0]["F1"].write(np.array([(*color, r) for _, _, r, color in FAR], "f4").tobytes())

        def tex(w, h, smooth=False):
            x = c.texture((w, h), 4, dtype="f2")
            x.filter = (moderngl.LINEAR if smooth else moderngl.NEAREST,) * 2
            x.repeat_x = x.repeat_y = False
            return x
        fb = c.framebuffer
        self.t_tree, self.t_run = c.texture((GW, GH), 4, dtype="f4"), c.texture((GW, GH), 1, dtype="f4")
        for x in (self.t_tree, self.t_run):
            x.filter = moderngl.NEAREST, moderngl.NEAREST
            x.repeat_x = x.repeat_y = False
        self.light = tex(W // 2, H // 2)
        self.pair = [(tex(GW, GH), tex(GW, GH, True)) for _ in range(3)]          # color and glow
        self.mip = [tex(GW >> i, GH >> i, True) for i in range(1, 6)]
        self.blur = [tex(GW >> i, GH >> i, True) for i in range(5)]
        self.f_light, self.f_pair = fb([self.light]), [fb(list(p)) for p in self.pair]
        self.f_mip, self.f_blur = [fb([x]) for x in self.mip], [fb([x]) for x in self.blur]
        self.f_out = fb([c.texture((W, H), 4, dtype="f1")])

    @staticmethod
    def put(p, **k):
        for n, v in k.items():
            if n in p:
                p[n].value = v

    def draw(self, pv, target, **tex):
        p, v = pv
        target.use()
        for i, (n, x) in enumerate(tex.items()):
            x.use(i)
            self.put(p, **{n: i})
        v.render(moderngl.TRIANGLES, 3)

    def render(self, frame):
        """one frame of the video as an RGB array"""
        frame = (frame + START) % FRAMES
        c = self.ctx
        t, step = frame / FPS * PACE, frame // POSE * POSE / FPS * PACE
        tn, tp = (x if x < T_END - SEAM else x - T_END for x in (t, step))
        a = tn - DROP                                                    # time since midnight
        flare = 1.1 * math.exp(-a / .5) if a > 0 else -.55 * ease(-1.0, -.12, a)
        hush = max(-flare, 0) / .55                                      # everything dims for a moment before it
        cells, run, lit, head = self.tree.at(tn)
        self.t_tree.write(cells.tobytes())
        self.t_run.write(run.tobytes())

        # the camera sways a little, which only the fireworks show
        yaw = -.04 + .20 * math.sin(2 * math.pi * (step / T_END - .16))
        at = np.array([0, .62, 0])
        eye = at + DIST * np.array([math.sin(yaw), 0, math.cos(yaw)])
        cw = unit(at - eye)
        cu = unit(np.cross(cw, (0, 1., 0)))
        cv = np.cross(cu, cw)

        # light, added up grain by grain
        self.f_light.use()
        self.f_light.clear()
        c.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        c.blend_func = moderngl.ONE, moderngl.ONE
        self.t_tree.use(0)
        for (p, v), end in ((self.willow, DROP + 4.5), (self.far, DARK)):
            if DROP < tn < end:
                self.put(p, T=tn, DROP=DROP, AT=BLOOM_AT, FLARE=flare, TREE=0, EYE=tuple(eye), CW=tuple(cw), CU=tuple(cu), CV=tuple(cv), ASP=W / H, TF=TAN, SHY=SHIFT)
                v.render(moderngl.POINTS)
        self.draw(self.led, self.f_light, S=self.t_run)
        c.disable(moderngl.BLEND)

        # room, then light in flat steps, then the reflection on the table
        turn = 2 * math.pi * step / T_END
        self.put(self.room[0], T=t, LP=turn, LOOP=T_END, HIT=DROP, HUSH=hush, LEFT=.62 * lit, RIGHT=.45 * lit)
        self.draw(self.room, self.f_pair[0], TREE=self.t_tree)
        star = np.zeros((2, 3), "f4")
        if 0 <= a < .26:
            d = np.array(BLOOM_AT) - eye
            z = d @ cw
            x, y = d @ cu / z / TAN * H / W, d @ cv / z / TAN + SHIFT
            star[0] = (x + 1) * GW / 2, (y + 1) * GH / 2, 18 * (1 - a / .26) * (1 if int(a * 30) % 2 == 0 else .7)
        if head:
            star[1] = *head, 6 if frame % 6 < 3 else 4
        self.cells[0]["STAR"].write(star.tobytes())
        self.draw(self.cells, self.f_pair[1], LIGHT=self.light, BACK=self.pair[0][0], SHINE=self.pair[0][1], TREE=self.t_tree)
        self.put(self.mirror[0], LP=turn)
        self.draw(self.mirror, self.f_pair[2], S=self.pair[1][0], SHINE=self.pair[1][1])

        # soft glow around the bright cells, then the grid is enlarged without smoothing
        src = self.pair[2][1]
        for x, f in zip(self.mip, self.f_mip):
            self.draw(self.down, f, S=src)
            src = x
        self.put(self.up[0], K=.62)
        for i in range(4, -1, -1):
            self.draw(self.up, self.f_blur[i], S=src, B=self.mip[i - 1] if i else self.pair[2][1])
            src = self.blur[i]
        k = int(a * 24) if a > 0 else 99
        shake = ((0, -2), (2, 1), (-2, 1), (1, -1), (-1, 0), (0, 1), (1, 0))[k] if k < 7 else (0, 0)
        self.put(self.final[0], SHAKE=shake, BLOOM=.30)
        self.draw(self.final, self.f_out, S=self.pair[2][0], B=src)
        return np.frombuffer(self.f_out.read(components=3), "u1").reshape(H, W, 3)[::-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=None, help="live window scale")
    ap.add_argument("--snap", help="save PNGs at these seconds and exit, e.g. 0,4.5,9.5")
    ap.add_argument("--out", default="snaps", help="output folder for --snap")
    ap.add_argument("--video", help="save as 60 fps mp4 (needs ffmpeg)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    sc = Scene()
    print(f"ready in {time.perf_counter() - t0:.1f}s, {sc.gpu}")

    if args.snap:
        os.makedirs(args.out, exist_ok=True)
        for s in sorted(float(v) for v in args.snap.split(",")):
            p = os.path.join(args.out, f"christmas_tree_{s:05.2f}.png")
            pygame.image.save(pygame.image.frombuffer(sc.render(round(s * FPS)).tobytes(), (W, H), "RGB"), p)
            print(f"saved {p}")
        return

    if args.video:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
               "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
               "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", args.video]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t1 = time.perf_counter()
        for i in range(FRAMES):
            proc.stdin.write(sc.render(i).tobytes())
            if i % 60 == 0:
                print(f"\r{i / FPS:5.1f}/{FRAMES / FPS:.1f} s", end="", flush=True)
        proc.stdin.close()
        if proc.wait():
            raise SystemExit("ffmpeg failed")
        print(f"\nwrote {args.video} ({time.perf_counter() - t1:.1f}s)")
        return

    pygame.init()
    scale = args.scale or min(1.0, (pygame.display.Info().current_h - 120) / H)
    win = pygame.display.set_mode((int(W * scale), int(H * scale)))
    pygame.display.set_caption("christmas tree")
    clock = pygame.time.Clock()
    start = time.perf_counter()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()
        im = sc.render(int((time.perf_counter() - start) * FPS))
        surf = pygame.image.frombuffer(im.tobytes(), (W, H), "RGB")
        win.blit(pygame.transform.smoothscale(surf, win.get_size()), (0, 0))
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()
    
