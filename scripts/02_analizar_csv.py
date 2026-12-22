r"""Analiza una prueba de caida de presion guardada en CSV.

El CSV debe tener tiempo (segundos), presion y temperatura DEL GAS.

Ejemplo:
    python scripts/02_analizar_csv.py prueba.csv --volume-l 10 --fluid Nitrogen ^
        --p-unit bar --gauge --t-unit C --skip-s 300 --limit-sccm 1.0

Importante:
  * La presion debe ser ABSOLUTA. Si tu sensor mide manometrica, usa --gauge
    (se suma --p-atm-pa, 101 325 Pa por defecto).
  * Los sccm dependen de la referencia: por defecto 0 C y 101 325 Pa
    (--ref-t-c 20 para 20 C).
  * La incertidumbre es la estadistica del ajuste (y --u-v-rel del volumen).
    No incluye offsets de calibracion de los sensores.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kairi_leaktest import leak  # noqa: E402
from kairi_leaktest.gas import gas_mass  # noqa: E402
from kairi_leaktest.simulate import simulate_decay  # noqa: E402

P_UNITS = {"pa": 1.0, "kpa": 1e3, "mbar": 1e2, "bar": 1e5, "psi": 6894.757293168}


def load(path, sep, decimal, time_col, p_col, t_col, p_unit, gauge, p_atm, t_unit):
    df = pd.read_csv(path, sep=sep, decimal=decimal)
    for c in (time_col, p_col, t_col):
        if c not in df.columns:
            raise SystemExit(f"Falta la columna '{c}'. Columnas: {list(df.columns)}")
    t = df[time_col].to_numpy(float)
    P = df[p_col].to_numpy(float) * P_UNITS[p_unit] + (p_atm if gauge else 0.0)
    T = df[t_col].to_numpy(float) + (273.15 if t_unit == "C" else 0.0)
    return t, P, T


def analyse(t, P, T, a, out_png):
    ref = (a.ref_t_c + 273.15, 101325.0)
    res, naive = leak.analyze_decay(t, P, T, a.volume_l / 1000.0, a.fluid,
                                    skip_s=a.skip_s, ref=ref, u_V_rel=a.u_v_rel)
    print(f"Puntos usados: {res.n_points}, ventana {res.t_span_s:.0f} s, fluido {a.fluid}, V = {a.volume_l} l")
    print(f"Referencia de sccm: {ref[0]-273.15:.0f} C, {ref[1]:.0f} Pa")
    print(f"\nFuga (masa con T medida): {res.sccm:.4g} +- {res.u_sccm:.2g} sccm "
          f"= {res.mbar_l_s:.3g} mbar*l/s")
    print(f"Solo presion (T fija al inicio): {naive.sccm:.4g} +- {naive.u_sccm:.2g} sccm")
    d = abs(naive.sccm - res.sccm)
    if d > 3 * max(res.u_sccm, 1e-12):
        print(f"  -> la temperatura cambia la estimacion en {d:.3g} sccm: no mires solo la presion")
    if a.limit_sccm is not None:
        print(f"\nLimite {a.limit_sccm} sccm: {leak.verdict(res, a.limit_sccm, a.k)} (k = {a.k})")
    keep = t >= t[0] + a.skip_s
    m = gas_mass(a.volume_l / 1000.0, T, P, a.fluid)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for x, y, lab in ((ax[0], P / 1e5, "presion absoluta (bar)"),
                      (ax[1], T - 273.15, "temperatura del gas (C)"),
                      (ax[2], (m - m[0]) * 1e6, "masa - masa inicial (mg)")):
        x.plot(t / 60, y, color="#8a8a8a", lw=1)
        x.plot(t[keep] / 60, y[keep], color="#2a6fb0", lw=1)
        x.set_xlabel("tiempo (min)")
        x.set_ylabel(lab)
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
        x.grid(True, color="#d9d9d9", lw=0.6)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"\nFigura: {out_png}")
    return res, naive


def selftest() -> int:
    df = simulate_decay(0.010, "Nitrogen", 6e5, 293.15, dT0_K=3.0, tau_T_s=600,
                        leak_sccm=0.5, duration_s=1800, sigma_P_Pa=5, sigma_T_K=0.02, seed=3)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sim.csv"
        out = pd.DataFrame({"tiempo_s": df.time_s, "p_bar_g": (df.pressure_pa - 101325) / 1e5,
                            "t_c": df.temp_k - 273.15})
        out.to_csv(p, sep=";", decimal=",", index=False)      # formato aleman/europeo
        a = argparse.Namespace(volume_l=10.0, fluid="Nitrogen", skip_s=0.0, u_v_rel=0.0,
                               ref_t_c=0.0, limit_sccm=1.0, k=2.0)
        t, P, T = load(p, ";", ",", "tiempo_s", "p_bar_g", "t_c", "bar", True, 101325.0, "C")
        res, naive = analyse(t, P, T, a, Path(d) / "x.png")
    ok = abs(res.sccm - 0.5) < 0.05 and naive.sccm > 10
    print("SELFTEST", "OK" if ok else "FALLO")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", type=Path)
    ap.add_argument("--volume-l", type=float, help="volumen cerrado en litros")
    ap.add_argument("--fluid", default="Nitrogen", help="nombre CoolProp (Nitrogen, Helium, Air, ...)")
    ap.add_argument("--sep", default=",")
    ap.add_argument("--decimal", default=".")
    ap.add_argument("--time-col", default="time_s")
    ap.add_argument("--p-col", default="pressure")
    ap.add_argument("--t-col", default="temp")
    ap.add_argument("--p-unit", choices=sorted(P_UNITS), default="pa")
    ap.add_argument("--gauge", action="store_true", help="la presion del CSV es manometrica")
    ap.add_argument("--p-atm-pa", type=float, default=101325.0)
    ap.add_argument("--t-unit", choices=["C", "K"], default="C")
    ap.add_argument("--skip-s", type=float, default=0.0, help="descartar el transitorio inicial (s)")
    ap.add_argument("--u-v-rel", type=float, default=0.0, help="incertidumbre relativa del volumen")
    ap.add_argument("--ref-t-c", type=float, default=0.0, help="temperatura de referencia de los sccm")
    ap.add_argument("--limit-sccm", type=float)
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.csv is None or a.volume_l is None:
        ap.error("hacen falta el CSV y --volume-l (o usa --selftest)")
    t, P, T = load(a.csv, a.sep, a.decimal, a.time_col, a.p_col, a.t_col,
                   a.p_unit, a.gauge, a.p_atm_pa, a.t_unit)
    analyse(t, P, T, a, a.out or ROOT / "reports" / "figures" / f"{a.csv.stem}_analisis.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
