"""Simulador de una prueba de caida de presion con fuga y transitorio termico.

Se conoce la fuga verdadera, asi se puede comprobar que ``analyze_decay`` la
recupera y cuanto se equivocaria un analisis que solo mira la presion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .gas import STD_REF, density, pressure_from_density, sccm_to_mdot


def simulate_decay(V_m3, fluid, P0_Pa, T_amb_K, dT0_K=0.0, tau_T_s=600.0,
                   leak_sccm=0.0, duration_s=1800.0, dt_s=1.0,
                   sigma_P_Pa=0.0, sigma_T_K=0.0, ref=STD_REF, seed=0) -> pd.DataFrame:
    """Devuelve time_s, pressure_pa, temp_k.

    El gas empieza a ``T_amb + dT0`` (p. ej. recien comprimido, dT0 > 0) y se
    equilibra con el ambiente con constante ``tau_T_s``. La masa baja linealmente
    con la fuga verdadera; la presion sale de invertir rho(T, P) = m / V.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration_s + dt_s / 2, dt_s)
    T = T_amb_K + dT0_K * np.exp(-t / tau_T_s)
    m0 = V_m3 * density(T[0], P0_Pa, fluid)
    m = m0 - sccm_to_mdot(leak_sccm, fluid, ref) * t
    P = pressure_from_density(T, m / V_m3, fluid)
    df = pd.DataFrame({
        "time_s": t,
        "pressure_pa": P + rng.normal(0, sigma_P_Pa, t.size),
        "temp_k": T + rng.normal(0, sigma_T_K, t.size),
    })
    df.attrs["true_leak_sccm"] = float(leak_sccm)
    return df
