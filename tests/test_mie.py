from ag_film_optics.core.mie import mie_sphere, size_parameter


def test_size_parameter_definition():
    # x = π d n_m / λ_vac
    d, n_m, lam = 2.0, 1.5, 0.55
    x = size_parameter(d, n_m, lam)
    assert abs(x - (3.141592653589793 * d * n_m / lam)) < 1e-12


def test_mie_qext_ge_qsca_nonabsorbing():
    r = mie_sphere(diameter_um=1.0, n_m=1.5, n_p=1.55, wavelength_um=0.55)
    assert r.Q_ext >= r.Q_sca - 1e-9
    assert r.Q_abs == r.Q_ext - r.Q_sca
    assert r.Q_sca > 0


def test_mie_small_particle_rayleigh_trend():
    # smaller x → smaller Q_sca
    small = mie_sphere(0.1, 1.5, 1.55, 0.55)
    large = mie_sphere(1.0, 1.5, 1.55, 0.55)
    assert small.x < large.x
    assert small.Q_sca < large.Q_sca
