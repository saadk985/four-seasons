#!/usr/bin/env python3
"""
lakeside.py -- a procedural four-season lakeside scene, rendered as a dot-matrix animation.

Everything is generated from maths: no images, no assets. The scene lives on a small grid
of dots (120 x 144), gets ordered-dithered and is shown as a dot matrix. Underneath it, a
code panel scrolls through this very file, like a live-coding reel.

    python lakeside.py                       # -> lakeside.mp4   (24 s, 480x848, 30 fps)
    python lakeside.py --loop-only           # exactly one seamless 20 s loop
    python lakeside.py --still 6.5           # one PNG of the scene at t = 6.5 s
    python lakeside.py --audio song.mp3      # mux your own music in
    python lakeside.py --credit "@you"       # your handle on the watermark and end card
    python lakeside.py --cell 6              # bigger output (720 px wide)
    python lakeside.py --no-code             # scene only, no code panel

Needs: numpy, Pillow, and the ffmpeg binary on your PATH.
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TAU = 2.0 * math.pi
FPS = 30
GW, GH = 120, 144                       # the scene grid, in dots
T_SEASON, T_CHANGE = 3.6, 1.4           # seconds a season holds / melts into the next
T_STEP = T_SEASON + T_CHANGE
LOOP = 4 * T_STEP                       # 20 s: summer > autumn > winter > spring > summer
SEASONS = ("summer", "autumn", "winter", "spring")
FAR, NEAR = 0.50, 0.705                 # far shore / near bank, as a fraction of scene height

# ------------------------------------------------------------------ palettes
#            summer           autumn           winter           spring
SKY_TOP = [(.40, .62, .56), (.74, .50, .30), (.58, .66, .80), (.58, .76, .82)]
SKY_HOR = [(.66, .80, .70), (.94, .76, .48), (.82, .87, .95), (.88, .91, .88)]
TREES = [(.12, .36, .22), (.58, .30, .10), (.34, .40, .52), (.30, .52, .36)]
WATER_FAR = [(.08, .50, .55), (.12, .48, .64), (.24, .32, .46), (.12, .52, .58)]
WATER_NEAR = [(.03, .30, .40), (.04, .30, .48), (.30, .38, .54), (.05, .34, .46)]
GRASS_DK = [(.24, .50, .08), (.62, .46, .08), (.60, .68, .86), (.26, .54, .14)]
GRASS_LT = [(.80, .92, .26), (.98, .80, .24), (.93, .96, 1.0), (.70, .90, .36)]
LEAF = [[(.05, .26, .07), (.22, .58, .10), (.72, .94, .28)],       # dark / mid / light
        [(.48, .07, .03), (.95, .38, .04), (1.0, .78, .18)],
        [(.30, .20, .12), (.45, .32, .20), (.70, .60, .50)],
        [(.28, .52, .18), (.55, .80, .32), (.98, .86, .90)]]
LIGHT = [(1.0, .96, .72), (1.0, .78, .42), (.88, .94, 1.0), (1.0, .95, .80)]
RAYS = [0.40, 0.46, 0.20, 0.34]
FALLING = [(.95, .35, .05), (1.0, .66, .10), (.72, .16, .05)]
SNOW = np.array((.92, .95, 1.0), np.float32)
BARK = np.array((.26, .15, .09), np.float32)


# ------------------------------------------------------------------ small maths
def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def blend(w, table):
    """mix the four per-season entries of a palette by the season weights w"""
    return np.tensordot(w, np.asarray(table, np.float32), axes=1)


def comp(base, layers):
    for rgb, a in layers:
        base = base * (1.0 - a[..., None]) + rgb * a[..., None]
    return base


def grad3(c, f):
    """three-stop colour ramp: c is (3,3), f in 0..1 with shape (H, W)"""
    f = f[..., None]
    lo = c[0] + (c[1] - c[0]) * np.clip(f * 2, 0, 1)
    hi = c[1] + (c[2] - c[1]) * np.clip(f * 2 - 1, 0, 1)
    return np.where(f < 0.5, lo, hi)


def blur(img, r=2):
    n = 2 * r + 1
    p = np.pad(img, ((r, r), (0, 0), (0, 0)), mode="edge")
    a = sum(p[i:i + GH] for i in range(n)) / n
    p = np.pad(a, ((0, 0), (r, r), (0, 0)), mode="edge")
    return sum(p[:, i:i + GW] for i in range(n)) / n


def put(mask, r, c):
    ok = (r >= 0) & (r < GH) & (c >= 0) & (c < GW)
    mask[r[ok], c[ok]] = True


def bezier(p0, p1, p2, n):
    s = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = (np.array(p, np.float32) for p in (p0, p1, p2))
    return (1 - s) ** 2 * p0 + 2 * s * (1 - s) * p1 + s ** 2 * p2


def osc(t, cycles, phase=0.0):
    """a sine that completes a whole number of cycles per LOOP, so the video loops cleanly"""
    return math.sin(TAU * cycles * t / LOOP + phase)


# ------------------------------------------------------------------ seasons
def phase(t):
    return (t % LOOP) / T_STEP          # 0..4 : which season, and how far through it


def season_weights(t):
    t = t % LOOP
    k = int(t // T_STEP)
    m = float(smooth((t - k * T_STEP - T_SEASON) / T_CHANGE))
    w = np.zeros(4, np.float32)
    w[k] += 1 - m
    w[(k + 1) % 4] += m
    return w


def leafage(t):       # full in summer, falls through autumn, bare in winter, buds back in spring
    u = phase(t)
    return float(1 - smooth((u - 1.35) / 0.75) + smooth((u - 3.05) / 0.85))


def snow_cover(t):    # settles early in winter and melts as spring arrives
    u = phase(t)
    return float(smooth((u - 2.0) / 0.4) * (1 - smooth((u - 3.05) / 0.7)))


def snowfall(t):
    u = phase(t)
    return float(smooth((u - 1.95) / 0.35) * (1 - smooth((u - 3.0) / 0.35)))


def leaf_fall(t):
    u = phase(t)
    return float(smooth((u - 1.3) / 0.25) * (1 - smooth((u - 2.15) / 0.3)))


def leaf_litter(t):   # fallen leaves gather in the grass through autumn, hidden under the snow
    u = phase(t)
    return float(smooth((u - 1.2) / 0.9) * (1 - smooth((u - 2.05) / 0.25)))


# ------------------------------------------------------------------ textures
def fft_noise(n, beta, seed):
    """tileable 1/f^beta noise in 0..1 (bigger beta = smoother)"""
    rng = np.random.default_rng(seed)
    F = np.fft.fft2(rng.standard_normal((n, n)))
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
    f[0, 0] = 1.0
    F *= f ** (-beta / 2.0)
    F[0, 0] = 0
    a = np.fft.ifft2(F).real
    return np.clip(0.5 + 0.5 * a / (2.5 * a.std()), 0, 1).astype(np.float32)


def samp(tex, u, v):
    """bilinear, wrapping lookup; u and v are in texels"""
    n = tex.shape[0]
    u0, v0 = np.floor(u), np.floor(v)
    fu, fv = u - u0, v - v0
    i0, j0 = u0.astype(np.int32) % n, v0.astype(np.int32) % n
    i1, j1 = (i0 + 1) % n, (j0 + 1) % n
    top = tex[j0, i0] * (1 - fu) + tex[j0, i1] * fu
    bot = tex[j1, i0] * (1 - fu) + tex[j1, i1] * fu
    return top * (1 - fv) + bot * fv


Y_, X_ = np.mgrid[0:GH, 0:GW]
X_ = X_.astype(np.float32)
Y_ = Y_.astype(np.float32)
X = (X_ + 0.5) / GW                      # 0..1 across
Y = (Y_ + 0.5) / GH                      # 0..1 down
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16
BAYER_FULL = np.tile(BAYER, (GH // 4 + 1, GW // 4 + 1))[:GH, :GW]


# ------------------------------------------------------------------ the scene
class Scene:
    def __init__(self, seed=11):
        rng = np.random.default_rng(seed)
        self.rng_seed = seed
        self.soft = fft_noise(256, 2.8, seed)
        self.mid = fft_noise(256, 1.7, seed + 1)
        self.rough = fft_noise(256, 0.9, seed + 2)
        self.R = rng.random((4, GH, GW)).astype(np.float32)
        self._build_tree()
        self._build_strands(rng)
        self._build_particles(rng)

    # ---- geometry that never changes ------------------------------------
    def _build_tree(self):
        wob = 0.012 * np.sin(Y * 9.0 + 1.0) + 0.006 * np.sin(Y * 23.0)
        left = 0.885 + wob - 0.045 * smooth((Y - 0.70) / 0.30)       # roots flare at the bottom
        self.trunk = X > left
        self.trunk_rim = self.trunk & (X - left < 2.2 / GW)
        # limbs: quadratic beziers (x, y in 0..1), start / end thickness in dots
        limbs = [((0.95, 0.20), (0.60, 0.04), (0.01, 0.31), 6.0, 1.3),     # the swing limb
                 ((0.88, 0.11), (0.68, -0.01), (0.42, 0.03), 3.0, 0.9),
                 ((0.58, 0.148), (0.44, 0.15), (0.30, 0.215), 1.8, 0.7),
                 ((0.80, 0.07), (0.70, 0.12), (0.64, 0.20), 1.6, 0.7)]
        mask = np.zeros((GH, GW), bool)
        self.limbs = []
        for p0, p1, p2, a, b in limbs:
            P = bezier(p0, p1, p2, 360) * (GW, GH)
            r = np.linspace(a, b, len(P))
            R = int(math.ceil(a))
            d = np.arange(-R, R + 1)
            dc, dr = np.meshgrid(d, d)
            cols = np.round(P[:, 0])[:, None, None].astype(int) + dc[None]
            rows = np.round(P[:, 1])[:, None, None].astype(int) + dr[None]
            inside = dc[None] ** 2 + dr[None] ** 2 <= r[:, None, None] ** 2 + 0.4
            put(mask, rows[inside], cols[inside])
            self.limbs.append(P)
        self.limb = mask
        self.limb_top = mask & ~np.roll(mask, 1, axis=0)
        main = self.limbs[0]
        self.main_x, self.main_y = main[::-1, 0], main[::-1, 1]       # x ascending, for np.interp

    def _build_strands(self, rng):
        P = self.limbs[0]
        n = 84
        idx = np.sort((rng.random(n) ** 0.85 * 0.95 + 0.03) * (len(P) - 1)).astype(int)
        self.s_x0 = P[idx, 0] + rng.uniform(-1, 1, n)
        self.s_y0 = P[idx, 1] + 1.5
        ln = GH * (0.10 + 0.30 * rng.random(n)) * np.where(self.s_x0 < GW * 0.5, 1.25, 0.8)
        self.s_len = np.maximum(6, np.minimum(ln, 0.56 * GH - self.s_y0))
        self.s_amp = rng.uniform(0.8, 2.6, n)
        self.s_m = rng.choice([3, 4, 5, 6], n)
        self.s_ph = rng.uniform(0, TAU, n)
        self.s_wid = rng.choice([0, 0, 1, 1], n)
        self.s_r = rng.random(n)
        nmax = int(self.s_len.max()) + 2
        self.H = rng.random((n, nmax))
        self.H2 = rng.random((n, nmax))

    def _build_particles(self, rng):
        def block(n, ks, ms):
            return dict(x=rng.random(n), y=rng.random(n), k=rng.choice(ks, n), m=rng.choice(ms, n),
                        ph=rng.uniform(0, TAU, n), r=rng.random(n), c=rng.integers(0, 3, n),
                        a=rng.uniform(0.02, 0.06, n))
        self.leaves = block(90, [2, 3, 4], [3, 4, 5, 6])
        self.flakes = block(280, [3, 4, 5, 6, 8], [3, 4, 5, 6])
        self.flies = dict(cx=rng.uniform(0.15, 0.8, 6), cy=rng.uniform(0.55, 0.85, 6),
                          ax=rng.uniform(0.05, 0.16, 6), ay=rng.uniform(0.03, 0.08, 6),
                          f1=rng.choice([1, 2, 3], 6), f2=rng.choice([2, 3, 4], 6),
                          ph=rng.uniform(0, TAU, 6), c=rng.integers(0, 3, 6))

    # ---- layers ----------------------------------------------------------
    def _backdrop(self, t, w):
        top, hor = blend(w, SKY_TOP), blend(w, SKY_HOR)
        sky = top + (hor - top) * smooth(Y / FAR)[..., None]
        cloud = samp(self.soft, X_ * 0.12 + 3 * osc(t, 1), Y_ * 0.16 + 2 * osc(t, 2, 1.0))
        sky = sky + ((cloud - 0.5) * 0.22)[..., None]
        glow = np.exp(-(((X - 0.40) * 1.3) ** 2 + ((Y - 0.20) * 1.7) ** 2) / 0.05)
        sky = sky + blend(w, LIGHT) * (glow * 0.32)[..., None]
        # distant tree line, hazy
        prof = samp(self.mid, X_[0] * 0.5 + 40, np.full(GW, 7.0))
        edge = FAR - 0.040 - 0.075 * prof
        tr = blend(w, TREES) * (0.75 + 0.5 * samp(self.mid, X_ * 1.1, Y_ * 1.1))[..., None]
        tr = tr * 0.62 + sky * 0.38
        m = (Y > edge[None, :]) & (Y < FAR + 0.012)
        return np.where(m[..., None], tr, sky)

    def _wood(self, w, S):
        bark = samp(self.mid, X_ * 1.3, Y_ * 0.18) * 0.7 + samp(self.rough, X_ * 0.9, Y_ * 0.5) * 0.3
        col = BARK * (0.45 + 1.1 * bark)[..., None]
        lit = blend(w, LIGHT)
        rim = self.trunk_rim | self.limb_top
        col = np.where(rim[..., None], np.clip(col + lit * 0.38, 0, 1), col)
        snow = (self.limb_top | (self.trunk_rim & (self.R[3] < 0.6))) & (self.R[2] < S * 1.25)
        col = np.where(snow[..., None], SNOW * 0.92, col)
        return col, (self.trunk | self.limb).astype(np.float32)

    def _swing(self, w, S, t):
        amp = 0.062 * (1 + 0.35 * osc(t, 2))
        th = amp * osc(t, 4, 0.6)                                    # 5 s per swing
        length = 0.54 * GH
        ax = np.array([0.515, 0.672]) * GW
        ay = np.interp(ax, self.main_x, self.main_y) + 1
        seat_x = np.array([0.495, 0.695]) * GW + length * math.sin(th)
        seat_y = 0.688 * GH - length * (1 - math.cos(th))
        rope, seat_top, seat_bot = (np.zeros((GH, GW), bool) for _ in range(3))
        s = np.linspace(0, 1, 260)
        for i in range(2):
            put(rope, np.round(ay[i] + (seat_y - ay[i]) * s).astype(int),
                np.round(ax[i] + (seat_x[i] - ax[i]) * s).astype(int))
        c = np.round(np.linspace(seat_x[0], seat_x[1], 90)).astype(int)
        r = np.round(np.linspace(seat_y, seat_y + 0.6, 90)).astype(int)
        put(seat_top, r, c)
        put(seat_bot, r + 1, c)
        put(seat_bot, r + 2, c)
        rope_c = np.array((.86, .74, .52), np.float32) * (1 - 0.6 * S) + SNOW * (0.6 * S)
        top_c = np.array((.72, .50, .26), np.float32) * (1 - 0.9 * S) + SNOW * (0.9 * S)
        rgb = np.zeros((GH, GW, 3), np.float32)
        rgb[rope] = rope_c
        rgb[seat_bot] = (.36, .20, .10)
        rgb[seat_top] = top_c
        a = (rope | seat_top | seat_bot).astype(np.float32) * 0.95
        return rgb, a, math.degrees(th)

    def _foliage(self, t, w, L, wind):
        # 1) the canopy mass along the top, ragged at its lower edge
        n = samp(self.mid, X_[0] * 0.35 + 3.1, np.full(GW, 5.0))
        edge = 0.14 + 0.07 * (n - 0.5) * 2 + 0.09 * smooth((0.55 - X_[0] / GW) / 0.55)
        edge = edge[None, :] + 0.006 * np.sin(TAU * 3 * t / LOOP + X * 9)
        clump = 0.6 * samp(self.mid, X_ * 0.9 + wind * 0.4, Y_ * 0.9 + 5) + 0.4 * self.R[0]
        mass = (Y < edge + 0.05 * (self.R[1] - 0.5)) & (clump < L * 1.08)
        # 2) hanging willow-like strands
        n_s, nmax = self.H.shape
        j = np.arange(nmax)[None, :]
        ln = self.s_len[:, None]
        frac = np.clip(j / ln, 0, 1)
        ok = (j < ln * (0.55 + 0.45 * L)) & (self.s_r[:, None] < 0.5 + 0.5 * L)
        sway = (self.s_amp[:, None] * np.sin(TAU * self.s_m[:, None] * t / LOOP + self.s_ph[:, None] + 2 * frac)
                + wind) * frac ** 1.3
        cx = np.round(self.s_x0[:, None] + sway).astype(int)
        cy = np.round(self.s_y0[:, None] + j).astype(int)
        twig, leafy = (np.zeros((GH, GW), bool) for _ in range(2))
        put(twig, cy[ok & (self.H2 < 0.9 + 0.1 * L)], cx[ok & (self.H2 < 0.9 + 0.1 * L)])
        if L > 0.03:
            keep = ok & (self.H < 0.12 + 0.8 * L)
            hw = np.round(self.s_wid[:, None] * L)
            for o in (-1, 0, 1):
                mo = keep & (abs(o) <= hw)
                put(leafy, cy[mo], cx[mo] + o)
        fol = mass | leafy
        # leaf colour: clumps of light and dark, plus per-leaf speckle
        n1 = samp(self.mid, X_ * 0.55 + wind * 0.05 + 11, Y_ * 0.55 + 3)
        n2 = samp(self.rough, X_ * 1.7, Y_ * 1.7)
        lf = smooth((0.65 * n1 + 0.35 * n2 - 0.22) / 0.55)
        col = grad3(blend(w, LEAF), lf)
        blossom = fol & (self.R[2] < 0.10 * w[3]) & (L < 1.0) & (L > 0.0)
        col = np.where(blossom[..., None], (1.0, .80, .86), col)
        # bare twigs, with a few beads of ice in winter
        rgb = np.where(fol[..., None], col, np.array((.20, .13, .09), np.float32))
        ice = np.zeros((GH, GW), bool)
        bm = ok & (self.H2 > 0.9)
        put(ice, cy[bm], cx[bm])
        rgb = np.where((ice & ~fol)[..., None], np.array((.88, .94, 1.0), np.float32), rgb)
        a = np.where(fol, 1.0, np.where(ice, 0.9 * w[2], np.where(twig, 0.9, 0.0))).astype(np.float32)
        return rgb, a

    def _lake(self, ground, up, t, w, S):
        d = np.clip((Y - FAR) / (NEAR - FAR), 0, 1)
        bank = NEAR + 0.012 * (samp(self.soft, X_[0] * 0.2 + 9, np.full(GW, 3.0)) - 0.5)
        wm = (Y >= FAR) & (Y < bank[None, :])
        water = blend(w, WATER_FAR) + (blend(w, WATER_NEAR) - blend(w, WATER_FAR)) * d[..., None]
        # the far shore and canopy, mirrored and rippled
        wob = 1.3 * np.sin(Y_ * 0.9 + TAU * 2 * t / LOOP) + 0.8 * np.sin(Y_ * 2.3 - TAU * 3 * t / LOOP)
        src_y = np.clip(np.round((FAR - (Y - FAR) * 1.25) * GH), 0, GH - 1).astype(int)
        src_x = np.clip(np.round(X_ + wob), 0, GW - 1).astype(int)
        refl = up[src_y, src_x]
        k = (0.60 * (1 - smooth(d * 0.9)))[..., None]
        water = water * (1 - k) + refl * k
        ripple = 0.5 + 0.5 * np.sin(Y_ * (1.4 + d * 1.3) + wob * 1.5 + 6 * samp(self.soft, X_ * 0.2, Y_ * 0.5))
        water = water * (0.82 + 0.34 * ripple)[..., None]
        # sparkles on the sun's path
        spread = 0.10 + 0.35 * d
        path = np.exp(-(((X - 0.40) / spread) ** 2))
        rate = 6 + (self.R[2] * 9).astype(int)
        f = (self.R[1] + rate * t / LOOP) % 1.0
        flash = np.where(f < 0.13, 1.0 - f / 0.13, 0.0)
        spark = flash * (self.R[0] < 0.25 + 0.45 * path) * (0.35 + 0.65 * path) * wm
        water = water + blend(w, LIGHT) * (spark * 1.1)[..., None]
        # snow dusting the ice in winter
        ice = (self.R[3] < 0.10 * w[2]) & wm
        water = np.where(ice[..., None], SNOW, water)
        # a dark line where the water meets the bank
        shore = wm & (Y > bank[None, :] - 1.4 / GH)
        water = np.where(shore[..., None], water * 0.6, water)
        ground[wm] = water[wm]
        return int((spark > 0.5).sum())

    def _meadow(self, ground, t, w, L, S, wind):
        bank = NEAR + 0.012 * (samp(self.soft, X_[0] * 0.2 + 9, np.full(GW, 3.0)) - 0.5)
        gm = Y >= bank[None, :]
        gy = np.clip((Y - NEAR) / (1 - NEAR), 0, 1)
        blade = samp(self.rough, X_ * 1.4 + 0.6 * wind * gy, Y_ * (0.9 + 0.0))
        patch = samp(self.soft, X_ * 0.07 + 5, Y_ * 0.10)
        f = smooth((0.35 * blade + 0.65 * patch - 0.15) / 0.5)
        dk, lt = blend(w, GRASS_DK), blend(w, GRASS_LT)
        g = dk + (lt - dk) * f[..., None]
        # the canopy's big shadow, dappled, in the lower left
        e = ((X - 0.27) / 0.50) ** 2 + ((Y - 0.90) / 0.15) ** 2
        sh = smooth((1.15 - e) / 0.55)
        dap = 0.65 + 0.7 * samp(self.mid, X_ * 0.8 + wind * 0.3, Y_ * 0.7 + 20)
        sh = np.clip(sh * dap, 0, 1) * (0.30 + 0.70 * L)
        g = g * (1 - 0.72 * sh)[..., None] + np.array((.02, .10, .12), np.float32) * (0.5 * sh)[..., None]
        # fallen leaves in autumn
        lit = self.R[0] < 0.13 * leaf_litter(t) * (0.5 + gy)
        lc = np.array(FALLING, np.float32)[(self.R[2] * 3).astype(int) % 3]
        g = np.where((lit & gm)[..., None], lc * 0.9, g)
        # snow
        cover = np.clip(S * 1.5 - 0.6 * samp(self.soft, X_ * 0.2, Y_ * 0.25) - 0.1 * self.R[1], 0, 1)
        snow_c = SNOW * (0.88 + 0.12 * blade[..., None]) * (1 - 0.18 * sh[..., None])
        g = g * (1 - cover[..., None]) + snow_c * cover[..., None]
        # spring flowers
        fl = (self.R[1] < 0.035 * w[3]) & (gy > 0.1)
        fc = np.array(((1, 1, .9), (1, .75, .85), (1, .9, .4)), np.float32)[(self.R[3] * 3).astype(int) % 3]
        g = np.where((fl & gm)[..., None], fc, g)
        ground[gm] = g[gm]

    # ---- things that move ------------------------------------------------
    def _particles(self, img, t, w):
        def dots(x, y, col, a=1.0):
            c, r = np.round(x * GW).astype(int), np.round(y * GH).astype(int)
            ok = (c >= 0) & (c < GW) & (r >= 0) & (r < GH)
            img[r[ok], c[ok]] = img[r[ok], c[ok]] * (1 - a) + col[ok] * a
            return c[ok], r[ok], col[ok]
        u = t / LOOP
        nl = nb = 0
        # autumn leaves
        p = self.leaves
        sel = p["r"] < leaf_fall(t)
        y = ((p["y"] + p["k"] * u * 1.2) % 1.2) - 0.1
        x = p["x"] + p["a"] * np.sin(TAU * p["m"] * u + p["ph"])
        cols = np.array(FALLING, np.float32)[p["c"]]
        s = sel & (y > 0) & (y < 1)
        nl = int(s.sum())
        c, r, col = dots(x[s], y[s], cols[s])
        for cc, rr, col_ in zip(c, r, col):                          # leaves are two dots wide
            if cc + 1 < GW:
                img[rr, cc + 1] = col_ * 0.85
        # snow
        p = self.flakes
        s = p["r"] < snowfall(t)
        y = ((p["y"] + p["k"] * u * 1.2) % 1.2) - 0.1
        x = p["x"] + p["a"] * 0.6 * np.sin(TAU * p["m"] * u + p["ph"])
        s = s & (y > 0) & (y < 1)
        dots(x[s], y[s], np.tile(SNOW, (int(s.sum()), 1)), 0.95)
        # butterflies
        vis = max(w[0], w[3])
        if vis > 0.25:
            f = self.flies
            bx = f["cx"] + f["ax"] * np.sin(TAU * f["f1"] * u + f["ph"])
            by = f["cy"] + f["ay"] * np.sin(TAU * f["f2"] * u + f["ph"] * 1.7)
            pal = np.array(((1, .95, .5), (1, .6, .2), (.8, .9, 1)), np.float32)[f["c"]]
            nb = len(bx)
            open_ = np.sin(TAU * 5 * t + f["ph"]) > 0
            c, r = np.round(bx * GW).astype(int), np.round(by * GH).astype(int)
            for i in range(nb):
                if 1 <= c[i] < GW - 1 and 1 <= r[i] < GH - 1:
                    img[r[i], c[i]] = (.15, .08, .05)
                    if open_[i]:
                        img[r[i], c[i] - 1] = pal[i]
                        img[r[i], c[i] + 1] = pal[i]
                    else:
                        img[r[i] - 1, c[i]] = pal[i]
        return nl, nb

    def _rays(self, img, t, w):
        sx, sy = 0.40 * GW, 0.12 * GH
        ang = np.arctan2(X_ - sx, Y_ - sy + 0.5)
        n = samp(self.soft, ang * 9 + 50, np.full_like(ang, 2.0) + 0.5 * osc(t, 2))
        ray = smooth((n - 0.46) / 0.30) ** 1.4
        dist = np.hypot((X_ - sx), (Y_ - sy) * 0.9) / GH
        fall = np.clip(1.15 - dist * 1.1, 0, 1) * smooth((Y - 0.08) / 0.2)
        pulse = 0.85 + 0.15 * osc(t, 2, 0.4)
        add = ray * fall * pulse * blend(w, RAYS) * (1 - 0.65 * self.trunk)
        img += blend(w, LIGHT) * add[..., None]

    def _grade(self, img, t):
        bright = np.clip(img - 0.62, 0, 1)
        img = img + 0.55 * blur(bright, 2)
        v = 1 - 0.34 * (((X - 0.5) * 1.45) ** 2 + ((Y - 0.5) * 1.15) ** 2)
        img = img * v[..., None]
        g = img.mean(-1, keepdims=True)
        img = g + (img - g) * 1.16
        rng = np.random.default_rng(int(t * FPS) + 1000)
        img = img + (rng.random((GH, GW, 1)) - 0.5) * 0.05
        return np.clip(img, 0, 1)

    def render(self, t):
        w = season_weights(t)
        L, S = leafage(t), snow_cover(t)
        wind = 1.1 * osc(t, 3) + 0.7 * osc(t, 7, 1.3)
        bg = self._backdrop(t, w)
        wood = self._wood(w, S)
        sw_rgb, sw_a, deg = self._swing(w, S, t)
        foliage = self._foliage(t, w, L, wind)
        layers = [wood, (sw_rgb, sw_a), foliage]
        up = comp(bg, layers)
        ground = bg.copy()
        sparkles = self._lake(ground, up, t, w, S)
        self._meadow(ground, t, w, L, S, wind)
        img = comp(ground, layers)
        leaves, flies = self._particles(img, t, w)
        self._rays(img, t, w)
        img = self._grade(img, t)
        info = dict(season=SEASONS[int(np.argmax(w))], sparkles=sparkles, leaves=leaves,
                    flies=flies, swing=deg)
        return img, info


# ------------------------------------------------------------------ code panel
def load_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf",
              "/System/Library/Fonts/Menlo.ttc", "C:/Windows/Fonts/consola.ttf",
              "/Library/Fonts/Courier New.ttf", "LiberationMono-Regular.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


TOKENS = re.compile(r"""(?P<com>\#.*)|(?P<str>"[^"\n]*"|'[^'\n]*')|(?P<num>\b\d[\d_]*\.?\d*(?:e-?\d+)?\b)"""
                    r"""|(?P<kw>\b(?:def|class|return|if|elif|else|for|while|in|import|from|as|with|not|and|or|is|"""
                    r"""lambda|try|except|raise|pass|break|continue|None|True|False)\b)|(?P<slf>\bself\b)""")
COLORS = dict(com=(98, 150, 118), str=(232, 190, 110), num=(240, 150, 100), kw=(240, 120, 140),
              slf=(150, 200, 230), txt=(206, 224, 218))


class Panel:
    def __init__(self, width, height, scale, source, title):
        self.w, self.h = width, height
        self.hb = int(round(26 * scale))
        self.view = height - self.hb
        fs = max(8, int(round(10.5 * scale)))
        font = load_font(fs)
        adv = font.getlength("M")
        self.lh = int(round(fs * 1.32))
        lines = source.expandtabs(4).split("\n")
        self.nl = len(lines)
        gut = int(adv * 5 + 6 * scale)
        strip = Image.new("RGB", (width, self.nl * self.lh), (7, 19, 19))
        d = ImageDraw.Draw(strip)
        for i, line in enumerate(lines):
            y = i * self.lh + 1
            d.text((4 * scale, y), f"{i + 1:>4}", font=font, fill=(58, 92, 86))
            pos, col = 0, 0
            for m in TOKENS.finditer(line):
                if m.start() > pos:
                    d.text((gut + pos * adv, y), line[pos:m.start()], font=font, fill=COLORS["txt"])
                d.text((gut + m.start() * adv, y), m.group(), font=font, fill=COLORS[m.lastgroup])
                pos = m.end()
            d.text((gut + pos * adv, y), line[pos:], font=font, fill=COLORS["txt"])
        arr = np.asarray(strip)
        self.strip = np.concatenate([arr, arr], 0)
        self.total = arr.shape[0]
        head = Image.new("RGB", (width, self.hb), (3, 12, 12))
        d = ImageDraw.Draw(head)
        hf = load_font(int(round(10 * scale)))
        d.text((8 * scale, 7 * scale), title, font=hf, fill=(206, 224, 218))
        msg = f"running \u00b7 {FPS} fps"
        d.text((width - 8 * scale - hf.getlength(msg), 7 * scale), msg, font=hf, fill=(206, 224, 218))
        d.ellipse((width - 8 * scale - hf.getlength(msg) - 12 * scale, 10 * scale,
                   width - 8 * scale - hf.getlength(msg) - 6 * scale, 16 * scale), fill=(90, 220, 140))
        self.head = np.asarray(head)

    def frame(self, t, start_line=0, speed=2.4):
        y0 = int((start_line + speed * t) * self.lh) % self.total
        crop = self.strip[y0:y0 + self.view].astype(np.int16)
        band = int(self.view * 0.36)
        cur = (y0 + band) // self.lh
        a = max(0, cur * self.lh - y0)
        crop[a:a + self.lh] += (10, 26, 26)
        return np.concatenate([self.head, np.clip(crop, 0, 255).astype(np.uint8)], 0)


# ------------------------------------------------------------------ the whole frame
class Renderer:
    def __init__(self, cell=4, credit="", code=True, levels=9):
        self.cell, self.credit, self.levels = cell, credit, levels
        self.scene = Scene()
        self.W, self.SH = GW * cell, GH * cell
        self.PH = int(round(self.SH * 0.478 / 2)) * 2 if code else 0
        self.H = self.SH + self.PH
        d = np.arange(cell) - (cell - 1) / 2
        dist = np.hypot(*np.meshgrid(d, d))
        m = np.clip(cell * 0.47 - dist + 0.5, 0, 1).astype(np.float32)
        self.mask = np.tile(m, (GH, GW))[..., None]
        sc = cell / 4.0
        self.sc = sc
        self.font = load_font(max(8, int(round(9 * sc))))
        self.font_big = load_font(int(round(18 * sc)))
        self.panel = None
        if code:
            try:
                src = open(os.path.abspath(__file__), encoding="utf-8").read()
            except OSError:
                src = "# source unavailable\n"
            self.panel = Panel(self.W, self.PH, sc, src, os.path.basename(__file__))
            self.start_line = next((i for i, l in enumerate(src.split("\n")) if "def _lake" in l), 0) - 2

    def _dither(self, img):
        n = self.levels - 1
        return np.floor(img * n + BAYER_FULL[..., None]) / n

    def _text(self, draw, xy, s, fill, anchor="la"):
        x, y = xy
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            draw.text((x + dx, y + dy), s, font=self.font, fill=(0, 0, 0), anchor=anchor)
        draw.text(xy, s, font=self.font, fill=fill, anchor=anchor)

    def scene_frame(self, t):
        img, st = self.scene.render(t)
        q = np.clip(self._dither(img), 0, 1)
        big = np.repeat(np.repeat(q, self.cell, 0), self.cell, 1) * self.mask
        pic = Image.fromarray((big * 255).astype(np.uint8))
        dr = ImageDraw.Draw(pic)
        sc = self.sc
        self._text(dr, (self.W - 8 * sc, 6 * sc), f"t {int(t // 60)}:{t % 60:05.2f}s", (235, 245, 240), "ra")
        if self.credit:
            self._text(dr, (8 * sc, self.SH - 38 * sc), self.credit, (235, 245, 240))
        status = (f"{st['season']}  \u00b7  sparkles {st['sparkles']}  \u00b7  "
                  f"leaves {st['leaves']}  \u00b7  swing {st['swing']:+.1f}\u00b0")
        self._text(dr, (8 * sc, self.SH - 22 * sc), status, (200, 225, 215))
        return np.asarray(pic)

    def frame(self, t, total=None):
        top = self.scene_frame(t)
        out = np.concatenate([top, self.panel.frame(t, self.start_line)], 0) if self.panel else top
        if total and total > LOOP + 1 and t > total - 3.4:                    # end card
            fade = float(smooth((t - (total - 3.4)) / 1.2))
            out = (out * (1 - fade)).astype(np.uint8)
            ta = float(smooth((t - (total - 2.6)) / 0.7))
            pic = Image.fromarray(out)
            dr = ImageDraw.Draw(pic)
            s = self.credit or os.path.basename(__file__)
            c = int(235 * ta)
            dr.text((self.W / 2, self.H / 2), s, font=self.font_big, fill=(c, c, c), anchor="mm")
            out = np.asarray(pic)
        return out


# ------------------------------------------------------------------ main
def encode(args):
    total = LOOP if args.loop_only else args.seconds
    r = Renderer(args.cell, args.credit, not args.no_code, args.levels)
    n = int(round(total * FPS))
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{r.W}x{r.H}", "-r", str(FPS), "-i", "-"]
    if args.audio:
        cmd += ["-i", args.audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k",
                "-af", f"afade=t=out:st={max(0, total - 2.5):.2f}:d=2.5", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", args.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write(np.ascontiguousarray(r.frame(i / FPS, None if args.loop_only else total)).tobytes())
        if i % 30 == 0:
            print(f"\r  frame {i}/{n}", end="", flush=True)
    p.stdin.close()
    p.wait()
    print(f"\r  wrote {args.out}  ({r.W}x{r.H}, {total:.1f}s, {FPS} fps)")


def main():
    ap = argparse.ArgumentParser(description="procedural four-season lakeside, as a dot-matrix animation")
    ap.add_argument("--out", default="lakeside.mp4")
    ap.add_argument("--seconds", type=float, default=LOOP + 4, help="length of the video (default 24)")
    ap.add_argument("--loop-only", action="store_true", help="render exactly one seamless 20 s loop")
    ap.add_argument("--still", type=float, metavar="T", help="write a PNG of the scene at time T and exit")
    ap.add_argument("--audio", help="audio file to mux in (mp3 / wav / m4a)")
    ap.add_argument("--credit", default="", help="text for the watermark and end card, e.g. @you")
    ap.add_argument("--cell", type=int, default=4, help="screen pixels per dot (4 -> 480 px wide)")
    ap.add_argument("--levels", type=int, default=9, help="colour levels per channel after dithering")
    ap.add_argument("--no-code", action="store_true", help="scene only, no code panel")
    args = ap.parse_args()
    if args.still is not None:
        r = Renderer(args.cell, args.credit, not args.no_code, args.levels)
        out = args.out if args.out.lower().endswith(".png") else "lakeside.png"
        Image.fromarray(r.frame(args.still)).save(out)
        print("wrote", out)
    else:
        encode(args)


if __name__ == "__main__":
    main()
