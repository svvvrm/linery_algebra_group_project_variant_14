#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Проектная работа, вариант 14: однополостный гиперболоид x^2/9 + y^2/9 - z^2/16 = 1, z in [-4, 4].

Вся логика линейной алгебры реализована через собственные функции скалярного,
векторного и смешанного произведений (dot, cross, triple). Функции numpy.dot,
numpy.cross, numpy.linalg.* НЕ используются; numpy нужен только для массивов,
элементарных функций и построения графиков.
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

OUT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(OUT, "fig")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

A, B, C = 3.0, 3.0, 4.0          # полуоси: x^2/A^2 + y^2/B^2 - z^2/C^2 = 1
ZMIN, ZMAX = -4.0, 4.0


# ---------------------------------------------------------------- векторная алгебра
def dot(u, v):
    """Скалярное произведение."""
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def cross(u, v):
    """Векторное произведение."""
    return (u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0])


def triple(u, v, w):
    """Смешанное произведение (u, v, w) = u . (v x w)."""
    return dot(u, cross(v, w))


def add(u, v):
    return (u[0] + v[0], u[1] + v[1], u[2] + v[2])


def sub(u, v):
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def mul(k, u):
    return (k * u[0], k * u[1], k * u[2])


def norm(u):
    return math.sqrt(dot(u, u))


def Q(p):
    """Левая часть уравнения поверхности минус 1: Q(p) = x^2/a^2 + y^2/b^2 - z^2/c^2 - 1."""
    return p[0] ** 2 / A ** 2 + p[1] ** 2 / B ** 2 - p[2] ** 2 / C ** 2 - 1.0


def grad(p):
    """Градиент F = x^2/a^2 + y^2/b^2 - z^2/c^2: нормаль к поверхности."""
    return (2 * p[0] / A ** 2, 2 * p[1] / B ** 2, -2 * p[2] / C ** 2)


def form(u, v):
    """Билинейная форма B(u, v) = u_x v_x/a^2 + u_y v_y/b^2 - u_z v_z/c^2."""
    return u[0] * v[0] / A ** 2 + u[1] * v[1] / B ** 2 - u[2] * v[2] / C ** 2


# ---------------------------------------------------------------- образующие
def gen_family1(phi):
    """Образующая 1-го семейства: точка горла и направляющий вектор (z = 4t)."""
    p0 = (A * math.cos(phi), B * math.sin(phi), 0.0)
    d = (-A * math.sin(phi), B * math.cos(phi), C)
    return p0, d


def gen_family2(phi):
    """Образующая 2-го семейства."""
    p0 = (A * math.cos(phi), B * math.sin(phi), 0.0)
    d = (A * math.sin(phi), -B * math.cos(phi), C)
    return p0, d


def generators_through(p):
    """Две образующие, проходящие через точку p поверхности.
    Направление d = (a cos psi, b sin psi, c); условие B(p, d) = 0 (d касается поверхности).
    Для a = b: cos(psi - alpha) = a z0 / (c r0)... решаем в общем виде через скалярное произведение."""
    x0, y0, z0 = p
    r0 = math.hypot(x0, y0)
    alpha = math.atan2(y0, x0)
    # B(p,d) = r0*a*cos(psi-alpha)/a^2 - z0*c/c^2 = 0  (a = b)
    cos_da = (A * z0) / (C * r0)
    da = math.acos(cos_da)
    res = []
    for s in (+1, -1):
        psi = alpha + s * da
        d = (A * math.cos(psi), B * math.sin(psi), C)
        res.append(d)
    return res


def line_pt(p0, d, t):
    return add(p0, mul(t, d))


def skew_or_intersect(l1, l2):
    """Смешанное произведение (P2-P1, d1, d2): 0 -> прямые компланарны."""
    (p1, d1), (p2, d2) = l1, l2
    return triple(sub(p2, p1), d1, d2)


def intersection(l1, l2):
    """Точка пересечения двух прямых через векторное и скалярное произведения.
    Возвращает (t1, t2, точка) или None, если прямые не пересекаются."""
    (p1, d1), (p2, d2) = l1, l2
    n = cross(d1, d2)
    nn = dot(n, n)
    if nn < 1e-12:
        return None                    # параллельны
    if abs(triple(sub(p2, p1), d1, d2)) > 1e-8:
        return None                    # скрещиваются
    w = sub(p2, p1)
    t1 = dot(cross(w, d2), n) / nn
    t2 = dot(cross(w, d1), n) / nn
    return t1, t2, line_pt(p1, d1, t1)


# ---------------------------------------------------------------- расчёты
def r_of_z(z):
    return A * math.sqrt(1 + z ** 2 / C ** 2)


def area(z):
    return math.pi * r_of_z(z) ** 2           # a = b -> круг


def main():
    res = {}

    # ---- 1. горловое кольцо и сечения
    res["neck_radius"] = r_of_z(0)
    res["radius_pm2"] = r_of_z(2)
    res["radius_pm4"] = r_of_z(4)
    res["area_0"] = area(0)
    res["area_2"] = area(2)
    res["area_4"] = area(4)
    res["volume"] = 9 * math.pi * (8 + 2 * 4 ** 3 / (3 * 16))   # интеграл S(z) dz от -4 до 4

    # ---- 2. проверка образующих: лежат на поверхности, d ⟂ grad
    max_q, max_dot = 0.0, 0.0
    for k in range(36):
        phi = 2 * math.pi * k / 36
        for fam in (gen_family1, gen_family2):
            p0, d = fam(phi)
            for t in np.linspace(-1, 1, 21):
                p = line_pt(p0, d, float(t))
                max_q = max(max_q, abs(Q(p)))
                g = grad(p)
                max_dot = max(max_dot, abs(dot(g, d)))
    res["max_Q_on_generators"] = max_q
    res["max_grad_dot_d"] = max_dot

    # ---- 3. две образующие через произвольную точку
    p_demo = (r_of_z(2) * math.cos(math.radians(40)), r_of_z(2) * math.sin(math.radians(40)), 2.0)
    d1, d2 = generators_through(p_demo)
    res["demo_point"] = p_demo
    res["demo_Q"] = Q(p_demo)
    res["demo_d1"] = d1
    res["demo_d2"] = d2
    res["demo_Q_line1"] = max(abs(Q(line_pt(p_demo, d1, t))) for t in np.linspace(-2, 2, 9))
    res["demo_Q_line2"] = max(abs(Q(line_pt(p_demo, d2, t))) for t in np.linspace(-2, 2, 9))

    # ---- 4. угол наклона образующих к оси z
    uz = (0.0, 0.0, 1.0)
    p0, d = gen_family1(0.7)
    cos_th = dot(d, uz) / norm(d)
    res["cos_theta"] = cos_th
    res["theta_deg"] = math.degrees(math.acos(cos_th))
    res["tan_theta"] = math.sqrt(d[0] ** 2 + d[1] ** 2) / d[2]

    # ---- 5. скрещивающиеся / пересекающиеся образующие (смешанное произведение)
    n_beam = 24
    phis = [2 * math.pi * k / n_beam for k in range(n_beam)]
    L1 = [gen_family1(p) for p in phis]
    L2 = [gen_family2(p) for p in phis]
    same_fam = max(abs(skew_or_intersect(L1[0], L1[j])) for j in range(1, n_beam))
    min_same = min(abs(skew_or_intersect(L1[0], L1[j])) for j in range(1, n_beam))
    cross_fam = max(abs(skew_or_intersect(L1[0], L2[j])) for j in range(n_beam))
    res["triple_same_family_min"] = min_same
    res["triple_same_family_max"] = same_fam
    res["triple_diff_family_max"] = cross_fam
    nodes = []
    for i in range(n_beam):
        for j in range(n_beam):
            r = intersection(L1[i], L2[j])
            if r is None:
                continue
            t1, t2, pt = r
            if -1 - 1e-9 <= t1 <= 1 + 1e-9 and -1 - 1e-9 <= t2 <= 1 + 1e-9:
                nodes.append(pt)
    res["n_nodes"] = len(nodes)

    # ---- 6. расход материала
    seg_len = norm(mul(2.0, gen_family1(0)[1]))          # t in [-1, 1], |d| = 5
    res["beam_length"] = seg_len
    res["beam_count_each_family"] = n_beam
    beams_total = 2 * n_beam * seg_len
    rings_z = [-4, -2, 0, 2, 4]
    rings_total = sum(2 * math.pi * r_of_z(z) for z in rings_z)
    res["beams_total"] = beams_total
    res["rings_total"] = rings_total
    res["material_total"] = beams_total + rings_total
    res["ring_lengths"] = {str(z): 2 * math.pi * r_of_z(z) for z in rings_z}
    # зависимость от n
    res["material_by_n"] = {str(n): 2 * n * seg_len + rings_total for n in (12, 24, 36, 48)}

    # ---- 7. разложение производной: радиальная и тангенциальная составляющие
    def drdz(z):
        return A * z / (C ** 2 * math.sqrt(1 + z ** 2 / C ** 2))

    res["drdz_at"] = {str(z): drdz(z) for z in (0, 1, 2, 4, 8, 40)}
    res["limit_slope"] = A / C

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)

    # ================================================================ графики
    # поверхность
    u = np.linspace(0, 2 * np.pi, 120)
    z = np.linspace(ZMIN, ZMAX, 60)
    U, Z = np.meshgrid(u, z)
    R = A * np.sqrt(1 + Z ** 2 / C ** 2)
    X, Y = R * np.cos(U), R * np.sin(U)

    # --- рис. 1: поверхность + 5 образующих + две через точку
    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, alpha=0.18, color="#4c78a8", linewidth=0, antialiased=True)
    cols = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
    tt = np.linspace(-1, 1, 50)
    for k, c in enumerate(cols):
        phi = 2 * math.pi * k / 5
        p0, d = gen_family1(phi)
        ax.plot(p0[0] + d[0] * tt, p0[1] + d[1] * tt, d[2] * tt, color=c, lw=2.2,
                label=f"$\\varphi={int(round(math.degrees(phi)))}^\\circ$")
    ax.legend(loc="upper left", fontsize=8, title="образующие I семейства")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title("Однополостный гиперболоид и пять прямых образующих")
    ax.view_init(elev=18, azim=35)
    fig.savefig(os.path.join(FIG, "fig1_generators5.png")); plt.close(fig)

    # --- рис. 2: две образующие через одну точку
    fig = plt.figure(figsize=(7.0, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, alpha=0.15, color="#4c78a8", linewidth=0)
    ts = np.linspace(-1.6, 1.6, 80)
    for d, c, lab in ((d1, "#d62728", "образующая I семейства"), (d2, "#2ca02c", "образующая II семейства")):
        xs = p_demo[0] + d[0] * ts / 1.0
        ys = p_demo[1] + d[1] * ts
        zs = p_demo[2] + d[2] * ts
        m = (zs >= ZMIN) & (zs <= ZMAX)
        ax.plot(xs[m], ys[m], zs[m], color=c, lw=2.4, label=lab)
    ax.scatter(*p_demo, color="k", s=45, zorder=5, label="$M_0$")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title("Через каждую точку поверхности проходят две прямые")
    ax.view_init(elev=15, azim=60)
    fig.savefig(os.path.join(FIG, "fig2_two_through_point.png")); plt.close(fig)

    # --- рис. 3: каркас башни (оба семейства + кольца)
    fig = plt.figure(figsize=(6.4, 7.4))
    ax = fig.add_subplot(111, projection="3d")
    nb = 24
    for k in range(nb):
        phi = 2 * math.pi * k / nb
        for fam, c in ((gen_family1, "#c0392b"), (gen_family2, "#1f5fa8")):
            p0, d = fam(phi)
            ax.plot(p0[0] + d[0] * tt, p0[1] + d[1] * tt, d[2] * tt, color=c, lw=0.8)
    th = np.linspace(0, 2 * np.pi, 200)
    for zr in rings_z:
        rr = r_of_z(zr)
        ax.plot(rr * np.cos(th), rr * np.sin(th), zr + 0 * th, color="k", lw=1.4)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title("Каркас башни: 2×24 прямых балок и 5 колец")
    ax.set_box_aspect((1, 1, 1.5))
    ax.view_init(elev=14, azim=30)
    fig.savefig(os.path.join(FIG, "fig3_tower_frame.png")); plt.close(fig)

    # --- рис. 4: сечения (вид сверху)
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    for zr, c in ((0, "#222222"), (2, "#2ca02c"), (-2, "#2ca02c"), (4, "#d62728"), (-4, "#d62728")):
        ax.plot(r_of_z(zr) * np.cos(th), r_of_z(zr) * np.sin(th), color=c, lw=1.8,
                ls="-" if zr >= 0 else "--",
                label=f"$z={zr:+d}$, $r={r_of_z(zr):.3f}$")
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Сечения плоскостями $z=\\mathrm{const}$ (вид сверху)")
    fig.savefig(os.path.join(FIG, "fig4_sections.png")); plt.close(fig)

    # --- рис. 5: площадь сечения от z
    zz = np.linspace(ZMIN, ZMAX, 400)
    SS = [area(float(v)) for v in zz]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(zz, SS, color="#1f5fa8", lw=2.2, label="$S(z)=9\\pi\\,(1+z^2/16)$")
    pts_z = [-4, -2, 0, 2, 4]
    ax.scatter(pts_z, [area(v) for v in pts_z], color="#d62728", zorder=5)
    for v in pts_z:
        ax.annotate(f"{area(v):.1f}", (v, area(v)), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xlabel("z"); ax.set_ylabel("S(z)")
    ax.set_title("Площадь поперечного сечения в зависимости от высоты")
    ax.set_ylim(0, 65)
    ax.legend()
    fig.savefig(os.path.join(FIG, "fig5_area.png")); plt.close(fig)

    # --- рис. 6: угол образующих и наклон меридиана
    zp = np.linspace(0, 20, 400)
    slope = [drdz(float(v)) for v in zp]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(zp, slope, color="#1f5fa8", lw=2.2, label="$dr/dz$ — наклон меридиана (гиперболы)")
    ax.axhline(A / C, color="#d62728", ls="--", lw=1.8, label="$\\tan\\theta=a/c=3/4$ — образующая")
    ax.set_xlabel("z"); ax.set_ylabel("tg угла с осью z")
    ax.set_title("Образующая (прямая) и меридиан (гипербола)")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(os.path.join(FIG, "fig6_angle.png")); plt.close(fig)

    # --- рис. 7: влияние параметров a и c (меридианное сечение y=0)
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.4))
    zc = np.linspace(-6, 6, 300)
    for a_, c_, col in ((2, 4, "#1f77b4"), (3, 4, "#d62728"), (4, 4, "#2ca02c")):
        axs[0].plot(a_ * np.sqrt(1 + zc ** 2 / c_ ** 2), zc, color=col, lw=2,
                    label=f"$a={a_}$, $\\theta={math.degrees(math.atan(a_ / c_)):.1f}^\\circ$")
        axs[0].plot(-a_ * np.sqrt(1 + zc ** 2 / c_ ** 2), zc, color=col, lw=2)
    axs[0].set_title("Меняем $a$ при $c=4$"); axs[0].set_xlabel("x"); axs[0].set_ylabel("z")
    axs[0].legend(fontsize=8); axs[0].set_xlim(-12, 12); axs[0].set_ylim(-6, 6)
    for a_, c_, col in ((3, 2, "#1f77b4"), (3, 4, "#d62728"), (3, 8, "#2ca02c")):
        axs[1].plot(a_ * np.sqrt(1 + zc ** 2 / c_ ** 2), zc, color=col, lw=2,
                    label=f"$c={c_}$, $\\theta={math.degrees(math.atan(a_ / c_)):.1f}^\\circ$")
        axs[1].plot(-a_ * np.sqrt(1 + zc ** 2 / c_ ** 2), zc, color=col, lw=2)
    axs[1].set_title("Меняем $c$ при $a=3$"); axs[1].set_xlabel("x"); axs[1].set_ylabel("z")
    axs[1].legend(fontsize=8); axs[1].set_xlim(-12, 12); axs[1].set_ylim(-6, 6)
    fig.savefig(os.path.join(FIG, "fig7_parameters.png")); plt.close(fig)

    # --- рис. 8: расход материала от числа балок
    ns = np.arange(6, 61, 2)
    mat = [2 * int(n) * seg_len + rings_total for n in ns]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(ns, mat, color="#1f5fa8", lw=2.2)
    ax.scatter([24], [2 * 24 * seg_len + rings_total], color="#d62728", zorder=5)
    ax.annotate(f"n=24: {2 * 24 * seg_len + rings_total:.1f}", (24, 2 * 24 * seg_len + rings_total),
                textcoords="offset points", xytext=(8, -14), fontsize=9)
    ax.set_xlabel("n — число балок в одном семействе"); ax.set_ylabel("общая длина, усл. ед.")
    ax.set_title("Общая длина материала $L(n)=20n+\\sum 2\\pi r(z_k)$")
    fig.savefig(os.path.join(FIG, "fig8_material.png")); plt.close(fig)

    print(json.dumps(res, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
