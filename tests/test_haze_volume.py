import numpy as np

from ag_film_optics.core.mie import build_mixture, monodisperse
from ag_film_optics.core.ray_engine import MaterialParams, run_engine
from ag_film_optics.core.volume import build_volume_optics


def test_ballistic_matches_exp_tau():
    d, w = monodisperse(2.0)
    mix = build_mixture(d, w, n_m=1.5, n_p=1.55, wavelength_um=0.55)
    vol = build_volume_optics(mix, phi=0.05, thickness_um=5.0)
    assert abs(vol.ballistic_T - np.exp(-vol.tau_ext)) < 1e-12


def test_transparent_haze_near_zero():
    mat = MaterialParams(phi=0.0, ag_thickness_um=5.0)
    r = run_engine("internal", mat, n_rays=1000, seed=1)
    assert r.haze.haze_pct < 1e-6
    assert abs(r.haze.Tt - 1.0) < 1e-9


def test_higher_phi_increases_haze():
    low = run_engine("internal", MaterialParams(phi=0.01), n_rays=8000, seed=0)
    high = run_engine("internal", MaterialParams(phi=0.08), n_rays=8000, seed=0)
    assert high.haze.haze_pct >= low.haze.haze_pct
