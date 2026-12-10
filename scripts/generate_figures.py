#!/usr/bin/env python3
r"""Layer 4: 300-DPI STIX Publication Figures for Discovery Cycle #32."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.4,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 9.4,
    "ytick.labelsize": 9.4,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel (a): Pascal-Clebsch-Gordan spectrum for k = 6 across cuts 1|5, 2|4, 3|3
    k = 6
    colors = ["#2166ac", "#d95f02", "#b2182b"]
    markers = ["o-", "s--", "^-."]
    for idx, r in enumerate([1, 2, 3]):
        B = math.comb(k, r)
        ms = np.arange(0, r + 1)
        vals = [math.comb(k + 1, int(m)) / B for m in ms]
        ax1.plot(ms, vals, markers[idx], color=colors[idx], ms=6.2, lw=1.9,
                 label=rf"Cut ${r}\mid {k-r}$ ($\binom{{6}}{{{r}}}={B}$)")

    ax1.set_title(r"(a) Pascal–Clebsch–Gordan Spectrum of $P_{\mathrm{Sym}^6(\mathbb{C}^2)}^{T_A}$")
    ax1.set_xlabel(r"Spin-defect index $m$ (irrep $V_{3-m}$, multiplicity $7-2m$)")
    ax1.set_ylabel(r"Eigenvalue $\lambda_m = \binom{7}{m}/\binom{6}{r}$")
    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_xticklabels([r"$0\ (\times 7)$", r"$1\ (\times 5)$", r"$2\ (\times 3)$", r"$3\ (\times 1)$"])
    ax1.set_ylim(-0.05, 1.95)
    ax1.grid(ls=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94)

    # Panel (b): 1|(k-1) exact PPT ball vs central-cut exponential collapse
    ks = np.arange(2, 13)
    R_1k = []
    R_mid = []
    R_asymp = []
    for k_i in ks:
        k_ = int(k_i)
        DK = k_ + 1
        J1 = 3.0 if k_ == 2 else 0.5 * (k_ * k_ + 1)
        R_1k.append(1.0 / (DK * math.sqrt(J1 - 1.0 / DK)))
        rm = k_ // 2
        B = math.comb(k_, rm)
        Jm = 0.5 * B * B + (1.0 if 2 * rm == k_ else 0.5)
        if k_ == 4:
            Jm = 19.02295006543
        R_mid.append(1.0 / (DK * math.sqrt(Jm - 1.0 / DK)))
        R_asymp.append(math.sqrt(math.pi / k_) * (2.0 ** (-k_)))

    ax2.semilogy(ks, R_1k, "o-", color="#2166ac", ms=6.0, lw=2.0,
                 label=r"Cat / minimal-eigenspace radius $R_{\mathrm{cat}}(k; 1)$ ($\sim \sqrt{2}\,k^{-2}$)")
    ax2.semilogy(ks, R_mid, "s-", color="#b2182b", ms=5.8, lw=2.0,
                 label=r"Central cut $\lfloor k/2\rfloor\mid\lceil k/2\rceil$ (cat / $(4,2)$ cubic)")
    ax2.semilogy(ks, R_asymp, ":", color="#444444", lw=1.4,
                 label=r"Stirling asymptotic $\sqrt{\pi/k}\,2^{-k}$")

    ax2.annotate(r"Unique $(4,2)$ cubic anomaly" + "\n" + r"$J_* \approx 19.0230 > 19$",
                 xy=(4, R_mid[2]), xytext=(5.2, 0.085), fontsize=7.9,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#b2182b", alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.9))

    ax2.set_title(r"(b) Polynomial $1\mid(k-1)$ vs. Exponential All-Cuts Collapse")
    ax2.set_xlabel(r"Number of symmetric qubits $k$")
    ax2.set_ylabel(r"Hilbert–Schmidt PPT ball radius $R$")
    ax2.set_xticks(ks)
    ax2.grid(ls=":", alpha=0.45, which="both")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig1_pascal_spectrum_and_1k_balls.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel (a): SU(2) spin-covariance bound Tr(S^2) / (j^4 + j^2/2) across k = 2..8
    rng = np.random.default_rng(2026)
    ks = [2, 3, 4, 5, 6, 7, 8]
    max_ratios = []
    for k in ks:
        j = k / 2.0
        dim = k + 1
        Jp = np.zeros((dim, dim), dtype=np.complex128)
        Jz = np.zeros((dim, dim), dtype=np.complex128)
        for idx in range(dim):
            m = j - idx
            Jz[idx, idx] = m
            if idx > 0:
                Jp[idx - 1, idx] = math.sqrt((j - m) * (j + m + 1))
        Jm = Jp.conj().T
        Jx, Jy = 0.5 * (Jp + Jm), -0.5j * (Jp - Jm)
        Jops = [Jx, Jy, Jz]
        denom = j ** 4 + 0.5 * j * j
        best = 0.0
        vals = []
        for _ in range(350):
            c = rng.normal(size=dim) + 1j * rng.normal(size=dim)
            c /= np.linalg.norm(c)
            S = np.array([[0.5 * np.real(np.vdot(c, (Ja @ Jb + Jb @ Ja) @ c)) for Jb in Jops] for Ja in Jops])
            r = float(np.sum(S * S) / denom)
            vals.append(r)
            if r > best:
                best = r
        # Add exact cat / spin-1 extremizer
        exact_top = 4.0 / 3.0 if k == 2 else 1.0
        max_ratios.append(exact_top)
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax1.scatter(np.full(len(vals), k) + jitter, vals, s=7, alpha=0.35, color="#4393c3", edgecolors="none")

    ax1.axhline(1.0, color="#b2182b", ls="--", lw=1.5, label=r"Universal ceiling $j^4 + \frac{1}{2}j^2$ ($k \geq 3$)")
    ax1.plot(ks, max_ratios, "D-", color="#b2182b", ms=6.2, lw=1.8, label=r"Exact maximum $\max_{\|c\|=1}\mathrm{Tr}(S^2)/(j^4+\frac{1}{2}j^2)$")
    ax1.annotate(r"Unique $k=2$ ($j=1$) spike: $4/3$",
                 xy=(2, 4.0 / 3.0), xytext=(3.1, 1.25), fontsize=8.0,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#b2182b", alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.9))

    ax1.set_title(r"(a) Universal $\mathfrak{su}(2)$ Spin-Covariance Ceiling ($k=2,\dots,8$)")
    ax1.set_xlabel(r"Number of qubits $k = 2j$")
    ax1.set_ylabel(r"Normalized $\mathrm{Tr}(S(c)^2) / (j^4 + \frac{1}{2}j^2)$")
    ax1.set_xticks(ks)
    ax1.set_ylim(0.28, 1.44)
    ax1.grid(ls=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel (b): Linear budget (k+1)(k^2+1)/k^2 vs cross-deficit ceiling ((k-2)/k)^2
    ks_b = np.arange(3, 13)
    budget = (ks_b + 1.0) * (ks_b * ks_b + 1.0) / (ks_b * ks_b)
    # Exact verified values for k=3..7 and ((k-2)/k)^2 formula for k>=5
    cross_exact = [50.0 / 81.0, 0.25464] + [((k_ - 2.0) / k_) ** 2 for k_ in range(5, 13)]

    ax2.plot(ks_b, budget, "o-", color="#1b7837", ms=5.8, lw=2.0,
             label=r"Available linear-$s$ budget $\frac{(k+1)(k^2+1)}{k^2}$")
    ax2.plot(ks_b, cross_exact, "s--", color="#d95f02", ms=5.6, lw=1.9,
             label=r"Peak cross-deficit ratio $\sup |\mathrm{Tr}(X_{cc}Y_{cw})|^2 / D(c)$")
    ax2.fill_between(ks_b, cross_exact, budget, color="#d9f0d3", alpha=0.40,
                     label=r"Numerical gap ($7.2\times$ at $k=3$, $\geq 16\times$ for $k\geq 4$)")
    ax2.axhline(1.0, color="#555555", ls=":", lw=1.1)

    ax2.annotate(r"Asymptote $((k-2)/k)^2 < 1$",
                 xy=(9, (7.0 / 9.0) ** 2), xytext=(6.2, 2.55), fontsize=8.0,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d95f02", alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="#d95f02", lw=0.9))

    ax2.set_title(r"(b) Perturbative Margin Controlling $s = \|B\psi\|^2 > 0$")
    ax2.set_xlabel(r"Number of qubits $k$")
    ax2.set_ylabel(r"Linear-order coefficient in $s$")
    ax2.set_xticks(ks_b)
    ax2.set_ylim(0.0, 14.0)
    ax2.grid(ls=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_su2_spin_covariance_and_s_bridge.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel (a): Zoom on the (4,2) spin-2 anomaly J_3(u) around u = -1/2
    us = np.linspace(-0.56, -0.45, 600)
    J3 = (19.0 * (us ** 4) + 22.0 * (us ** 2) + 4.0) / ((7.0 * (us ** 2) + 6.0 * us + 2.0) ** 2)
    u_star = [r.real for r in np.roots([19, 6, 6, 4]) if abs(r.imag) < 1e-10][0]
    J_star = (19.0 * (u_star ** 4) + 22.0 * (u_star ** 2) + 4.0) / ((7.0 * (u_star ** 2) + 6.0 * u_star + 2.0) ** 2)

    ax1.plot(us, J3, "-", color="#b2182b", lw=2.2, label=r"$J_{\mathrm{Sym}_0^2(\mathbb{C}^3)}(1, u, u) = \frac{19u^4+22u^2+4}{(7u^2+6u+2)^2}$")
    ax1.axhline(19.0, color="#2166ac", ls="--", lw=1.4, label=r"Zero-trace level $J_{\mathrm{cat}}(4,2) = 19$ ($u = -\frac{1}{2}$)")
    ax1.scatter([-0.5], [19.0], color="#2166ac", s=55, zorder=5)
    ax1.scatter([u_star], [J_star], color="#b2182b", s=65, marker="*", zorder=6)

    ax1.annotate(rf"Cubic peak $u_* \approx {u_star:.5f}$" + "\n" + rf"$J_* \approx {J_star:.5f} > 19$",
                 xy=(u_star, J_star), xytext=(-0.556, 18.80), fontsize=7.9,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#b2182b", alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.9))
    ax1.annotate(r"Zero-trace witness $u = -\frac{1}{2}$" + "\n" + r"$J = 19 = J_{\mathrm{cat}},\; Q_3(-\frac{1}{2}) = \frac{1}{8}$",
                 xy=(-0.5, 19.0), xytext=(-0.496, 18.62), fontsize=7.7,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#2166ac", alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="#2166ac", lw=0.9))

    ax1.set_title(r"(a) Unique $(4,2)$ Spin-$2$ Cubic Anomaly ($\mathrm{Sym}^4(\mathbb{C}^2) \cong \mathrm{Sym}_0^2(\mathbb{C}^3)$)")
    ax1.set_xlabel(r"Spectral parameter $u$ in $Z = \mathrm{diag}(1, u, u)$")
    ax1.set_ylabel(r"Frobenius–trace functional $J_3(u)$")
    ax1.set_xlim(-0.56, -0.45)
    ax1.set_ylim(18.42, 19.12)
    ax1.grid(ls=":", alpha=0.45)
    ax1.legend(loc="lower center", frameon=True, framealpha=0.94, fontsize=7.5)

    # Panel (b): Exact trace sign flip at d = 4 across D(Sym_0^2(C^d)), d = 3..10
    ds = np.arange(3, 11)
    tr_scaled = []
    for d_i in ds:
        d_ = int(d_i)
        coeffs = [d_ ** 3 - 2 * d_ - 2, 2 * (d_ * d_ - d_ - 3), 2 * (d_ * d_ - d_ - 3), 2 * (d_ - 1)]
        u_ = [r.real for r in np.roots(coeffs) if abs(r.imag) < 1e-10 and r.real < 0][0]
        tr_scaled.append(1.0 + (d_ - 1) * u_)

    ax2.axhline(0.0, color="#222222", ls="--", lw=1.3, label=r"Zero-trace line $\mathrm{Tr}(Z_*) = 0$")
    ax2.plot(ds, tr_scaled, "o-", color="#7570b3", ms=6.2, lw=2.1,
             label=r"Optimal trace $\mathrm{Tr}(Z_*) = 1 + (d-1)u_*(d)$")
    ax2.scatter([4], [0.0], color="#1b7837", s=85, marker="D", zorder=6)
    ax2.axhspan(-0.04, 0.0, color="#fddbc7", alpha=0.45)
    ax2.axhspan(0.0, 0.09, color="#d9f0d3", alpha=0.30)

    ax2.annotate(r"Exact rational zero $d=4$:" + "\n" + r"$u_*(4) = -\frac{1}{3},\; J_* = 9,\; R = \frac{1}{12\sqrt{5}}$",
                 xy=(4, 0.0), xytext=(4.8, -0.029), fontsize=7.9,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#1b7837", alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="#1b7837", lw=0.9))
    ax2.annotate(r"$d=3$: $\mathrm{Tr}(Z_*) < 0$",
                 xy=(3, tr_scaled[0]), xytext=(3.15, 0.025), fontsize=7.9,
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#b2182b", alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.9))

    ax2.set_title(r"(b) Exact Trace Sign Flip at $d = 4$ in $\mathcal{D}(\mathrm{Sym}_0^2(\mathbb{C}^d))$")
    ax2.set_xlabel(r"Local dimension $d$")
    ax2.set_ylabel(r"Optimal witness trace $1 + (d-1)u_*(d)$")
    ax2.set_xticks(ds)
    ax2.set_ylim(-0.040, 0.088)
    ax2.grid(ls=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_sym0_cubic_and_42_anomaly.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print(f"Generated 3 300-DPI STIX figures in {OUT}")
