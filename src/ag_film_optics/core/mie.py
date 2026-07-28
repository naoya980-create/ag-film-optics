"""媒質中 Mie 散乱（Bohren–Huffman）。

相対屈折率 m = n_p / n_m、サイズパラメータ x = π d n_m / λ_vac。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class MieResult:
    x: float
    m: complex
    Q_sca: float
    Q_ext: float
    Q_abs: float
    Q_back: float
    g: float
    mu: NDArray[np.floating]
    phase: NDArray[np.floating]
    cdf: NDArray[np.floating]


def size_parameter(diameter_um: float, n_m: float, wavelength_um: float) -> float:
    return float(np.pi * diameter_um * n_m / wavelength_um)


def mie_coefficients(m: complex, x: float, *, n_angles: int = 181) -> MieResult:
    """単一球 Mie。非偏光散乱強度から μ=cosθ の PDF を構築。"""
    if x <= 0:
        raise ValueError("size parameter x must be positive")

    nstop = int(x + 4.0 * x ** (1.0 / 3.0) + 2.0)
    nmax = nstop
    nmx = int(max(nstop, abs(m * x)) + 15)

    # logarithmic derivative D_n(y), y=mx, downward recurrence (Bohren–Huffman)
    y = m * x
    D = np.zeros(nmx + 1, dtype=np.complex128)
    for n in range(nmx, 0, -1):
        D[n - 1] = n / y - 1.0 / (D[n] + n / y)

    # Riccati–Bessel ψ_n(x), χ_n(x)
    psi = np.zeros(nmax + 1, dtype=np.float64)
    chi = np.zeros(nmax + 1, dtype=np.float64)
    psi[0] = np.sin(x)
    chi[0] = np.cos(x)
    psi[1] = np.sin(x) / x - np.cos(x)
    chi[1] = np.cos(x) / x + np.sin(x)
    for n in range(2, nmax + 1):
        psi[n] = (2 * n - 1) / x * psi[n - 1] - psi[n - 2]
        chi[n] = (2 * n - 1) / x * chi[n - 1] - chi[n - 2]

    xi = psi + 1j * chi

    an = np.zeros(nmax, dtype=np.complex128)
    bn = np.zeros(nmax, dtype=np.complex128)
    for n in range(1, nmax + 1):
        psi_n, psi_nm1 = psi[n], psi[n - 1]
        xi_n, xi_nm1 = xi[n], xi[n - 1]
        Dn = D[n]
        an[n - 1] = ((Dn / m + n / x) * psi_n - psi_nm1) / ((Dn / m + n / x) * xi_n - xi_nm1)
        bn[n - 1] = ((m * Dn + n / x) * psi_n - psi_nm1) / ((m * Dn + n / x) * xi_n - xi_nm1)

    ns = np.arange(1, nmax + 1)
    Q_sca = float((2.0 / x**2) * np.sum((2 * ns + 1) * (np.abs(an) ** 2 + np.abs(bn) ** 2)))
    Q_ext = float((2.0 / x**2) * np.sum((2 * ns + 1) * np.real(an + bn)))
    Q_abs = Q_ext - Q_sca
    Q_back = float((1.0 / x**2) * np.abs(np.sum((2 * ns + 1) * ((-1) ** ns) * (an - bn))) ** 2)

    # asymmetry factor
    g = 0.0
    if Q_sca > 0 and nmax >= 2:
        s = 0.0
        for n in range(1, nmax):
            s += (
                n
                * (n + 2)
                / (n + 1)
                * np.real(an[n - 1] * np.conj(an[n]) + bn[n - 1] * np.conj(bn[n]))
            )
            s += (2 * n + 1) / (n * (n + 1)) * np.real(an[n - 1] * np.conj(bn[n - 1]))
        g = float(4.0 / (x**2 * Q_sca) * s)

    mu = np.linspace(-1.0, 1.0, n_angles)
    S1 = np.zeros(n_angles, dtype=np.complex128)
    S2 = np.zeros(n_angles, dtype=np.complex128)
    pi0 = np.zeros(n_angles)
    pi1 = np.ones(n_angles)
    for n in range(1, nmax + 1):
        pi_n = pi1
        tau_n = n * mu * pi_n - (n + 1) * pi0
        fn = (2 * n + 1) / (n * (n + 1))
        S1 += fn * (an[n - 1] * pi_n + bn[n - 1] * tau_n)
        S2 += fn * (an[n - 1] * tau_n + bn[n - 1] * pi_n)
        pi_next = ((2 * n + 1) * mu * pi_n - (n + 1) * pi0) / n
        pi0, pi1 = pi_n, pi_next

    intensity = 0.5 * (np.abs(S1) ** 2 + np.abs(S2) ** 2).real
    integ = float(np.trapezoid(intensity, mu))
    phase = intensity / integ if integ > 0 else np.full_like(intensity, 0.5)
    # CDF for inverse transform on mu grid
    dmu = np.diff(mu)
    mid = 0.5 * (phase[:-1] + phase[1:])
    cdf = np.zeros(n_angles)
    cdf[1:] = np.cumsum(mid * dmu)
    if cdf[-1] > 0:
        cdf /= cdf[-1]
    else:
        cdf = (mu + 1.0) / 2.0

    return MieResult(
        x=float(x),
        m=complex(m),
        Q_sca=Q_sca,
        Q_ext=Q_ext,
        Q_abs=Q_abs,
        Q_back=Q_back,
        g=g,
        mu=mu,
        phase=phase,
        cdf=cdf,
    )


def mie_sphere(
    diameter_um: float,
    n_m: float,
    n_p: complex | float,
    wavelength_um: float,
    *,
    n_angles: int = 181,
) -> MieResult:
    m = complex(n_p) / float(n_m)
    x = size_parameter(diameter_um, n_m, wavelength_um)
    return mie_coefficients(m, x, n_angles=n_angles)


def sample_scattering_mu(mie: MieResult, rng: np.random.Generator, size: int = 1) -> NDArray:
    u = rng.random(size)
    return np.interp(u, mie.cdf, mie.mu)


@dataclass
class MixtureMie:
    diameters_um: NDArray[np.floating]
    weights: NDArray[np.floating]
    results: list[MieResult]
    sigma_sca_um2: float
    sigma_ext_um2: float
    mean_diameter_um: float

    def sample_mu(self, rng: np.random.Generator, size: int = 1) -> NDArray:
        areas = np.pi * (self.diameters_um / 2.0) ** 2
        sca_w = np.array([w * r.Q_sca * a for w, r, a in zip(self.weights, self.results, areas)])
        total = sca_w.sum()
        p = sca_w / total if total > 0 else np.ones_like(sca_w) / len(sca_w)
        idx = rng.choice(len(self.results), size=size, p=p)
        out = np.empty(size)
        for i, mi in enumerate(self.results):
            sel = idx == i
            n = int(sel.sum())
            if n:
                out[sel] = sample_scattering_mu(mi, rng, n)
        return out


def build_mixture(
    diameters_um: NDArray[np.floating],
    weights: NDArray[np.floating],
    n_m: float,
    n_p: complex | float,
    wavelength_um: float,
) -> MixtureMie:
    w = np.asarray(weights, dtype=float)
    d = np.asarray(diameters_um, dtype=float)
    w = w / w.sum()
    results = [mie_sphere(float(di), n_m, n_p, wavelength_um) for di in d]
    areas = np.pi * (d / 2.0) ** 2
    sigma_sca = float(np.sum(w * np.array([r.Q_sca for r in results]) * areas))
    sigma_ext = float(np.sum(w * np.array([r.Q_ext for r in results]) * areas))
    return MixtureMie(
        diameters_um=d,
        weights=w,
        results=results,
        sigma_sca_um2=sigma_sca,
        sigma_ext_um2=sigma_ext,
        mean_diameter_um=float(np.sum(w * d)),
    )


def lognormal_diameters(
    median_um: float,
    sigma_ln: float,
    n_bins: int = 12,
    span_sigma: float = 3.0,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    ln_m = np.log(median_um)
    edges = np.linspace(ln_m - span_sigma * sigma_ln, ln_m + span_sigma * sigma_ln, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    d = np.exp(centers)
    pdf = np.exp(-0.5 * ((centers - ln_m) / max(sigma_ln, 1e-12)) ** 2)
    pdf = pdf * np.diff(edges)
    pdf /= pdf.sum()
    return d, pdf


def monodisperse(diameter_um: float) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    return np.array([diameter_um], dtype=float), np.array([1.0], dtype=float)
