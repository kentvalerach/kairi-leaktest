"""Fuga por caida de presion: masa de gas real, no solo presion.

Idea: una caida de presion puede ser fuga o puede ser que el gas se enfrie
(tras llenar, comprimir calienta el gas y luego se equilibra con la pared).
Calculando la MASA m = V * rho(T, P) con CoolProp en cada instante, el efecto
de la temperatura medida queda dentro de la cuenta y solo cambia m si sale gas.

Convenio: fuga positiva = la masa baja con el tiempo.
Limites: hace falta medir la temperatura DEL GAS (no solo la ambiente); un
gradiente de temperatura dentro del volumen o una temperatura mal medida
dejan un sesgo que esta herramienta no corrige.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .gas import STD_REF, gas_mass, mdot_to_pa_m3_s, mdot_to_sccm, pa_m3_s_to_mbar_l_s


@dataclass
class LeakResult:
    mdot_kg_s: float
    u_mdot_kg_s: float
    sccm: float
    u_sccm: float
    pa_m3_s: float
    mbar_l_s: float
    n_points: int
    t_span_s: float
    method: str


def _result(mdot, u_mdot, fluid, ref, n, span, method):
    sccm = float(mdot_to_sccm(mdot, fluid, ref))
    u_sccm = float(mdot_to_sccm(u_mdot, fluid, ref))
    pa = float(mdot_to_pa_m3_s(mdot, fluid, ref))
    return LeakResult(float(mdot), float(u_mdot), sccm, u_sccm, pa,
                      float(pa_m3_s_to_mbar_l_s(pa)), int(n), float(span), method)


def two_point_rate(V, T1, P1, T2, P2, dt, fluid):
    """Caudal masico de fuga (kg/s) entre dos instantes."""
    return (gas_mass(V, T1, P1, fluid) - gas_mass(V, T2, P2, fluid)) / dt


def two_point_uncertainty(V, T1, P1, T2, P2, dt, fluid, u_V=0.0, u_P=0.0, u_T=0.0, u_dt=0.0):
    """Incertidumbre tipica (kg/s) por propagacion de primer orden (GUM).

    Errores de P y T en los dos instantes tratados como INDEPENDIENTES (es lo
    conservador: un offset comun del sensor se cancelaria en la diferencia).
    Derivadas parciales por diferencias centrales.
    """
    names = ["V", "T1", "P1", "T2", "P2", "dt"]
    x0 = np.array([V, T1, P1, T2, P2, dt], float)
    u = np.array([u_V, u_T, u_P, u_T, u_P, u_dt], float)

    def f(x):
        return two_point_rate(x[0], x[1], x[2], x[3], x[4], x[5], fluid)

    var = 0.0
    for i in range(len(x0)):
        if u[i] == 0:
            continue
        h = 1e-5 * abs(x0[i])
        xp, xm = x0.copy(), x0.copy()
        xp[i] += h
        xm[i] -= h
        var += ((f(xp) - f(xm)) / (2 * h) * u[i]) ** 2
    return float(np.sqrt(var))


def analyze_two_points(V, T1, P1, T2, P2, dt, fluid, ref=STD_REF, **u) -> LeakResult:
    mdot = two_point_rate(V, T1, P1, T2, P2, dt, fluid)
    um = two_point_uncertainty(V, T1, P1, T2, P2, dt, fluid, **u)
    return _result(mdot, um, fluid, ref, 2, dt, "dos puntos")


def analyze_decay(t_s, P_Pa, T_K, V_m3, fluid, skip_s=0.0, ref=STD_REF, u_V_rel=0.0):
    """Ajuste lineal de la masa frente al tiempo (con la T medida en cada punto).

    ``skip_s`` descarta el transitorio termico inicial. La incertidumbre es el
    error estandar de la pendiente (solo estadistico) combinado con
    ``u_V_rel`` (incertidumbre relativa del volumen). No incluye offsets de
    calibracion de los sensores de presion y temperatura.
    Devuelve (LeakResult de masa con T medida, LeakResult con T fija al inicio).
    El segundo es lo que saldria mirando solo la presion: sirve para ver cuanto
    sesgo mete la temperatura.
    """
    t = np.asarray(t_s, float)
    P = np.asarray(P_Pa, float)
    T = np.asarray(T_K, float)
    keep = t >= (t[0] + skip_s)
    if keep.sum() < 3:
        raise ValueError("menos de 3 puntos tras descartar el transitorio")
    t, P, T = t[keep], P[keep], T[keep]
    span = t[-1] - t[0]

    def fit(mass, method):
        r = stats.linregress(t, mass)
        mdot = -r.slope
        u = np.hypot(r.stderr, abs(mdot) * u_V_rel)
        return _result(mdot, u, fluid, ref, len(t), span, method)

    m_T = gas_mass(V_m3, T, P, fluid)
    m_fixed = gas_mass(V_m3, np.full_like(T, T[0]), P, fluid)
    return fit(m_T, "masa con T medida"), fit(m_fixed, "solo presion (T fija)")


def verdict(res: LeakResult, limit_sccm: float, k: float = 2.0) -> str:
    """PASS / FAIL / INCONCLUSIVO frente a un limite, con cobertura k.

    PASS solo si el caudal + k*u queda por debajo del limite; FAIL solo si
    caudal - k*u lo supera; en medio, la medida no basta para decidir.
    """
    if res.sccm + k * res.u_sccm < limit_sccm:
        return "PASS"
    if res.sccm - k * res.u_sccm > limit_sccm:
        return "FAIL"
    return "INCONCLUSIVO"


def min_detectable_leak(V, T, P, fluid, dP_min, dt, ref=STD_REF) -> float:
    """Fuga (sccm) que baja la presion dP_min (Pa) en dt segundos, a T fija."""
    dm = gas_mass(V, T, P, fluid) - gas_mass(V, T, P - dP_min, fluid)
    return float(mdot_to_sccm(dm / dt, fluid, ref))


def time_to_resolve(V, T, P, fluid, leak_sccm, dP_min, ref=STD_REF) -> float:
    """Segundos que tarda una fuga de ``leak_sccm`` en bajar la presion dP_min."""
    from .gas import sccm_to_mdot

    dm = gas_mass(V, T, P, fluid) - gas_mass(V, T, P - dP_min, fluid)
    return float(dm / sccm_to_mdot(leak_sccm, fluid, ref))
