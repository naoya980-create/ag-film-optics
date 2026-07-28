import numpy as np

from ag_film_optics.core.surface import fresnel_rt, refract_reflect


def test_fresnel_normal_incidence_energy():
    n1, n2 = 1.0, 1.5
    R, T, ct, tir = fresnel_rt(1.0, n1, n2)
    assert not tir
    assert abs(R + T - 1.0) < 1e-12
    # amplitude reflectance (n1-n2)/(n1+n2)
    r = (n1 - n2) / (n1 + n2)
    assert abs(R - r * r) < 1e-12


def test_fresnel_tir():
    R, T, ct, tir = fresnel_rt(np.cos(np.deg2rad(60)), 1.5, 1.0)
    # 60° from normal in glass to air: critical ~41.8°, so TIR
    assert tir
    assert R == 1.0 and T == 0.0


def test_refract_reflect_unit():
    inc = np.array([0.0, 0.0, 1.0])
    nrm = np.array([0.0, 0.0, 1.0])
    refr, refl, R, T = refract_reflect(inc, nrm, 1.0, 1.5)
    assert refr is not None
    assert abs(np.linalg.norm(refr) - 1) < 1e-12
    assert abs(np.linalg.norm(refl) - 1) < 1e-12
    assert abs(R + T - 1) < 1e-12
