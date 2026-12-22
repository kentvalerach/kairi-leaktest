import numpy as np
import pytest

from kairi_leaktest import gas, leak
from kairi_leaktest.simulate import simulate_decay

R = 8.314462618


def test_z_factor_known_behaviour():
    assert abs(gas.z_factor(293.15, 1e5, "Nitrogen") - 1) < 2e-3      # casi ideal a 1 bar
    assert gas.z_factor(300.0, 300e5, "Hydrogen") > 1.15               # hidrogeno a 300 bar
    assert 1.05 < gas.z_factor(300.0, 200e5, "Helium") < 1.15


def test_density_matches_ideal_gas_at_low_pressure():
    M = 0.0280134
    ideal = 1e4 * M / (R * 293.15)
    assert abs(gas.density(293.15, 1e4, "Nitrogen") / ideal - 1) < 1e-3


def test_unit_conversions():
    m = gas.sccm_to_mdot(2.5, "Nitrogen")
    assert gas.mdot_to_sccm(m, "Nitrogen") == pytest.approx(2.5)
    # misma masa: referenciada a 20 C el numero de sccm sube en 293,15/273,15
    r20 = gas.mdot_to_sccm(m, "Nitrogen", ref=(293.15, 101325.0))
    assert r20 / 2.5 == pytest.approx(293.15 / 273.15, rel=2e-3)
    assert gas.pa_m3_s_to_mbar_l_s(1.0) == pytest.approx(10.0)


def test_uncertainty_propagation_matches_monte_carlo():
    V, T, P1, P2, dt = 0.010, 293.15, 6.00e5, 5.99e5, 600.0
    u = dict(u_P=20.0, u_T=0.05)
    analytic = leak.two_point_uncertainty(V, T, P1, T, P2, dt, "Nitrogen", **u)
    rng = np.random.default_rng(0)
    n = 20000
    mc = leak.two_point_rate(
        V, T + rng.normal(0, 0.05, n), P1 + rng.normal(0, 20, n),
        T + rng.normal(0, 0.05, n), P2 + rng.normal(0, 20, n), dt, "Nitrogen")
    assert analytic == pytest.approx(mc.std(), rel=0.05)


def test_exact_recovery_without_noise_or_thermal_transient():
    V = 0.010
    df = simulate_decay(V, "Nitrogen", 6e5, 293.15, leak_sccm=1.0, duration_s=900)
    a, b = leak.analyze_decay(df.time_s, df.pressure_pa, df.temp_k, V, "Nitrogen")
    assert a.sccm == pytest.approx(1.0, rel=1e-6)
    assert b.sccm == pytest.approx(1.0, rel=1e-6)     # con T constante ambos coinciden


def test_temperature_transient_fools_pressure_only_analysis():
    V = 0.010
    kw = dict(dT0_K=3.0, tau_T_s=600, duration_s=1800, sigma_P_Pa=5, sigma_T_K=0.02, seed=1)
    for true in (0.0, 0.5):
        df = simulate_decay(V, "Nitrogen", 6e5, 293.15, leak_sccm=true, **kw)
        a, b = leak.analyze_decay(df.time_s, df.pressure_pa, df.temp_k, V, "Nitrogen")
        assert abs(a.sccm - true) < 0.05          # masa con T medida: recupera la fuga
        assert b.sccm > 10                        # solo presion: parece una fuga enorme


def test_verdict_logic():
    def res(s, u):
        return leak.LeakResult(0, 0, s, u, 0, 0, 10, 100, "x")
    assert leak.verdict(res(0.1, 0.05), 1.0) == "PASS"
    assert leak.verdict(res(2.0, 0.1), 1.0) == "FAIL"
    assert leak.verdict(res(0.95, 0.1), 1.0) == "INCONCLUSIVO"


def test_sizing_roundtrip():
    V, T, P, dP = 0.010, 293.15, 6e5, 10.0
    t = leak.time_to_resolve(V, T, P, "Nitrogen", 0.5, dP)
    assert leak.min_detectable_leak(V, T, P, "Nitrogen", dP, t) == pytest.approx(0.5, rel=1e-6)


def test_too_few_points_after_skip():
    df = simulate_decay(0.01, "Nitrogen", 6e5, 293.15, duration_s=10, dt_s=1)
    with pytest.raises(ValueError):
        leak.analyze_decay(df.time_s, df.pressure_pa, df.temp_k, 0.01, "Nitrogen", skip_s=9)
