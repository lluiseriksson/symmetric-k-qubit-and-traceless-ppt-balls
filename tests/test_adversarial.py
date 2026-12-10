#!/usr/bin/env python3
"""Layer 3: Adversarial Pytest Suite for Discovery Cycle #32."""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent


def sym_embedding_2(k: int, r: int) -> np.ndarray:
    DA, DB, DK = r + 1, k - r + 1, k + 1
    V = np.zeros((DA * DB, DK), dtype=np.float64)
    for m in range(DK):
        for a in range(max(0, m - (k - r)), min(r, m) + 1):
            b = m - a
            V[a * DB + b, m] = math.sqrt(math.comb(r, a) * math.comb(k - r, b) / math.comb(k, m))
    assert np.allclose(V.T @ V, np.eye(DK), atol=1e-12)
    return V


def eval_J_cut(V: np.ndarray, DA: int, DB: int, DK: int, Z: np.ndarray) -> tuple[float, np.ndarray]:
    Z = Z / np.linalg.norm(Z)
    V_t = V.reshape(DA, DB, DK)
    T1 = np.tensordot(V_t, np.conj(Z), axes=([0], [0])).transpose(1, 0, 2)
    XS = np.einsum("pij,qji->pq", T1, np.conj(T1), optimize=True)
    tr = float(np.real(np.trace(XS)))
    n2 = float(np.real(np.sum(np.abs(XS) ** 2)))
    return (n2 / (tr * tr) if tr > 1e-14 else 0.0), XS


@pytest.mark.parametrize("k,r", [(2, 1), (3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (6, 3), (7, 3)])
def test_pascal_clebsch_gordan_spectrum(k: int, r: int):
    DA, DB, DK = r + 1, k - r + 1, k + 1
    V = sym_embedding_2(k, r)
    P = V @ V.T
    P_TA = P.reshape(DA, DB, DA, DB).transpose(2, 1, 0, 3).reshape(DA * DB, DA * DB)
    eigs = np.sort(np.linalg.eigvalsh(P_TA))
    B = math.comb(k, r)
    expected = []
    for m in range(r + 1):
        expected.extend([math.comb(k + 1, m) / B] * (k + 1 - 2 * m))
    expected = np.sort(np.array(expected))
    assert np.allclose(eigs, expected, atol=1e-12)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 8])
def test_su2_spin_covariance_identity_and_bound(k: int):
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
    A0 = np.zeros((dim, k))
    A1 = np.zeros((dim, k))
    for m in range(k):
        A0[m, m] = math.sqrt((k - m) / k)
        A1[m + 1, m] = math.sqrt((m + 1) / k)

    rng = np.random.default_rng(100 + k)
    cap = 2.0 if k == 2 else j ** 4 + 0.5 * j * j
    for _ in range(400):
        c = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        c /= np.linalg.norm(c)
        u, v = A1.T @ c, -A0.T @ c
        p0, p1, q0, q1 = A0 @ u, A1 @ v, A0 @ v, A1 @ u
        XS = np.outer(p0, p0.conj()) + np.outer(p1, p1.conj()) + np.outer(q0, q1.conj()) + np.outer(q1, q0.conj())
        cc = np.outer(c, c.conj())
        XS_su2 = (2.0 / (k * k)) * (Jx @ cc @ Jx + Jy @ cc @ Jy + Jz @ cc @ Jz - (j * j) * cc)
        assert np.allclose(XS, XS_su2, atol=1e-12)
        S = np.array([[0.5 * np.real(np.vdot(c, (Ja @ Jb + Jb @ Ja) @ c)) for Jb in Jops] for Ja in Jops])
        assert np.sum(S * S) <= cap + 1e-11
        mvec = np.array([np.real(np.vdot(c, J @ c)) for J in Jops])
        n2_su2 = (4.0 / (k ** 4)) * (np.sum(S * S) - (2 * j * j - 0.5) * np.sum(mvec ** 2) + j ** 4)
        assert abs(np.real(np.sum(np.abs(XS) ** 2)) - n2_su2) < 1e-12


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_1k_global_bfgs_matches_exact_formula(k: int):
    V = sym_embedding_2(k, 1)
    DA, DB, DK = 2, k, k + 1
    target_J = 3.0 if k == 2 else 0.5 * (k * k + 1)
    rng = np.random.default_rng(200 + k)
    best_J = 0.0
    for _ in range(12):
        x0 = rng.normal(size=2 * DA * DB)
        res = minimize(
            lambda x: -eval_J_cut(V, DA, DB, DK, (x[:DA*DB] + 1j * x[DA*DB:]).reshape(DA, DB))[0],
            x0, method="BFGS", options={"gtol": 1e-9, "maxiter": 400},
        )
        best_J = max(best_J, -res.fun)
    assert abs(best_J - target_J) < 1e-6


@pytest.mark.parametrize("k,r", [(3, 1), (4, 1), (5, 2), (6, 3), (7, 3)])
def test_cat_boundary_state_npt_ray(k: int, r: int):
    V = sym_embedding_2(k, r)
    DA, DB, DK = r + 1, k - r + 1, k + 1
    Z_cat = np.zeros((DA, DB), dtype=np.float64)
    Z_cat[0, DB - 1] = 1.0 / math.sqrt(2)
    Z_cat[DA - 1, 0] = 1.0 / math.sqrt(2)
    J, XS = eval_J_cut(V, DA, DB, DK, Z_cat)
    B = math.comb(k, r)
    expected_J = 0.5 * B * B + (1.0 if 2 * r == k else 0.5)
    assert abs(J - expected_J) < 1e-12
    tr = float(np.trace(XS))
    X0 = XS - (tr / DK) * np.eye(DK)
    kappa = (tr / DK) / float(np.sum(X0 * X0))
    rho_star = (1.0 / DK) * np.eye(DK) - kappa * X0
    eigs_rho = np.linalg.eigvalsh(rho_star)
    assert eigs_rho[0] > 1e-6
    # Verify perturbed ray is valid state and strictly NPT
    eps = 0.05
    rho_eps = (1.0 / DK) * np.eye(DK) - (1.0 + eps) * kappa * X0
    assert np.linalg.eigvalsh(rho_eps)[0] > 0.0
    rho_full = V @ rho_eps @ V.T
    rho_TA = rho_full.reshape(DA, DB, DA, DB).transpose(2, 1, 0, 3).reshape(DA * DB, DA * DB)
    psi = Z_cat.reshape(DA * DB)
    assert float(psi @ rho_TA @ psi) < -1e-6


@pytest.mark.parametrize("d,u_ref,J_ref", [
    (3, -0.50865285, 19.02295007),
    (4, -1.0 / 3.0, 9.0),
    (5, -0.24629946, 6.72618190),
    (6, -0.19545606, 5.80760502),
])
def test_sym0_universal_cubic_and_complex_bfgs(d: int, u_ref: float, J_ref: float):
    # Check cubic root & exact J
    coeffs = [d ** 3 - 2 * d - 2, 2 * (d * d - d - 3), 2 * (d * d - d - 3), 2 * (d - 1)]
    roots = [r.real for r in np.roots(coeffs) if abs(r.imag) < 1e-10 and r.real < 0]
    assert len(roots) == 1
    u = roots[0]
    assert abs(u - u_ref) < 1e-7
    s1 = 1.0 + (d - 1) * u
    s2 = 1.0 + (d - 1) * u * u
    s4 = 1.0 + (d - 1) * (u ** 4)
    tr0 = 0.5 * (s2 + s1 * s1) - s2 / d
    n2_0 = 0.5 * (s2 * s2 + s4) - 2.0 * s4 / d + (s2 / d) ** 2
    J = n2_0 / (tr0 * tr0)
    assert abs(J - J_ref) < 1e-7

    # Unconstrained complex BFGS for d <= 5
    if d <= 5:
        def neg_J(x):
            Z = (x[:d*d] + 1j * x[d*d:]).reshape(d, d)
            Z = Z / np.linalg.norm(Z)
            M = Z @ Z.conj()
            tr_ = 0.5 * (1.0 + abs(np.trace(Z)) ** 2) - np.real(np.trace(M)) / d
            if tr_ <= 1e-14:
                return 0.0
            n2S = 0.25 * (1.0 + 2.0 * np.sum(np.abs(Z @ Z) ** 2) + abs(np.trace(Z @ Z)) ** 2)
            n20 = n2S - 2.0 * np.sum(np.abs(0.5 * (M + M.T)) ** 2) / d + (np.real(np.trace(M)) / d) ** 2
            return -float(np.real(n20) / (tr_ * tr_))
        rng = np.random.default_rng(500 + d)
        best = 0.0
        for _ in range(12):
            res = minimize(neg_J, rng.normal(size=2 * d * d), method="BFGS", options={"gtol": 1e-9})
            best = max(best, -res.fun)
        assert abs(best - J) < 1e-6


def test_4_2_anomaly_matches_sym0_d3():
    V = sym_embedding_2(4, 2)
    rng = np.random.default_rng(4242)
    best = 0.0
    for _ in range(15):
        res = minimize(
            lambda x: -eval_J_cut(V, 3, 3, 5, x.reshape(3, 3))[0],
            rng.normal(size=9), method="BFGS", options={"gtol": 1e-11},
        )
        best = max(best, -res.fun)
    assert best > 19.0229
    assert abs(best - 19.02295006543) < 1e-8


def test_lean_source_integrity():
    lean_src = (ROOT / "lean" / "SymmetricKQubitAndTracelessPPTBalls.lean").read_text(encoding="utf-8")
    assert not re.search(r"\bsorry\b", lean_src)
    assert "axiom " not in lean_src
    assert len(re.findall(r"^theorem t\d+_", lean_src, flags=re.M)) == 36
    assert len(re.findall(r"^#print axioms SymmetricKQubitPPT\.t\d+_", lean_src, flags=re.M)) == 36
