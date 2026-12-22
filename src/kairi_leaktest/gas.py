"""Propiedades de gas real con CoolProp y conversiones de caudal de fuga.

Todo en SI: K, Pa, m3, kg. ``fluid`` es un nombre de CoolProp
('Nitrogen', 'Helium', 'Air', 'Argon', 'Hydrogen', ...).

Condicion de referencia (``ref``): por defecto 0 C y 101 325 Pa. Muchos
equipos dan sccm a 20 C: pasa ``ref=(293.15, 101325.0)`` si es tu caso. Un
caudal en sccm no significa nada sin decir a que referencia esta dado.
"""
from __future__ import annotations

import numpy as np
from CoolProp.CoolProp import PropsSI

STD_REF = (273.15, 101325.0)  # (T en K, P en Pa)


def _out(x):
    return float(x) if np.ndim(x) == 0 else np.asarray(x, dtype=float)


def density(T_K, P_Pa, fluid: str):
    """Densidad de gas real en kg/m3 (acepta escalares o arrays)."""
    return _out(PropsSI("D", "T", np.asarray(T_K, float), "P", np.asarray(P_Pa, float), fluid))


def z_factor(T_K, P_Pa, fluid: str):
    """Factor de compresibilidad Z = P / (rho R_esp T)."""
    return _out(PropsSI("Z", "T", np.asarray(T_K, float), "P", np.asarray(P_Pa, float), fluid))


def pressure_from_density(T_K, rho, fluid: str):
    """Presion en Pa a partir de T y densidad (inversa de ``density``)."""
    return _out(PropsSI("P", "T", np.asarray(T_K, float), "D", np.asarray(rho, float), fluid))


def gas_mass(V_m3: float, T_K, P_Pa, fluid: str):
    """Masa de gas (kg) en un volumen cerrado V."""
    return V_m3 * density(T_K, P_Pa, fluid)


def std_density(fluid: str, ref=STD_REF) -> float:
    return density(ref[0], ref[1], fluid)


def mdot_to_sccm(mdot_kg_s, fluid: str, ref=STD_REF):
    """kg/s -> cm3/min medidos a la condicion de referencia."""
    return np.asarray(mdot_kg_s) / std_density(fluid, ref) * 1e6 * 60.0


def sccm_to_mdot(sccm, fluid: str, ref=STD_REF):
    """cm3/min a la referencia -> kg/s."""
    return np.asarray(sccm) * std_density(fluid, ref) / (1e6 * 60.0)


def mdot_to_pa_m3_s(mdot_kg_s, fluid: str, ref=STD_REF):
    """kg/s -> Pa*m3/s (flujo pV a la presion de referencia)."""
    return np.asarray(mdot_kg_s) / std_density(fluid, ref) * ref[1]


def pa_m3_s_to_mbar_l_s(x):
    """1 mbar*l/s = 0,1 Pa*m3/s."""
    return np.asarray(x) * 10.0
