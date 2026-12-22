r"""Demostracion con datos simulados: la temperatura imita una fuga.

Un deposito de 10 l con nitrogeno a 6 bar, recien comprimido (gas 3 K por
encima del ambiente), se enfria durante la prueba. Se simulan dos casos:
sin fuga y con una fuga de 0,5 sccm (a 0 C, 101 325 Pa). Se comparan el analisis
que solo mira la presion y el que calcula la masa con la temperatura medida.

Uso:
    python scripts/01_demo_simulado.py          # imprime y guarda la figura
    python scripts/01_demo_simulado.py --selftest
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kairi_leaktest import leak  # noqa: E402
from kairi_leaktest.simulate import simulate_decay  # noqa: E402

V, FLUID = 0.010, "Nitrogen"
KW = dict(dT0_K=3.0, tau_T_s=600, duration_s=1800, sigma_P_Pa=5, sigma_T_K=0.02, seed=1)
INK, GREY, BLUE = "#222222", "#8a8a8a", "#2a6fb0"


def run_case(true_sccm):
    df = simulate_decay(V, FLUID, 6e5, 293.15, leak_sccm=true_sccm, **KW)
    a, b = leak.analyze_decay(df.time_s, df.pressure_pa, df.temp_k, V, FLUID)
    return df, a, b


def selftest() -> int:
    ok = True
    for true in (0.0, 0.5):
        _, a, b = run_case(true)
        ok &= abs(a.sccm - true) < 0.05 and b.sccm > 10
    print("SELFTEST", "OK" if ok else "FALLO")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "figures" / "demo_temperatura.png")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    print(f"Deposito {V*1000:.0f} l, {FLUID}, 6 bar, gas 3 K sobre el ambiente al llenar, tau = 600 s")
    print(f"{'fuga real (sccm)':>18} {'masa con T (sccm)':>22} {'solo presion (sccm)':>22}")
    cases = {}
    for true in (0.0, 0.5):
        df, ra, rb = run_case(true)
        cases[true] = (df, ra, rb)
        print(f"{true:>18.2f} {ra.sccm:>14.3f} +- {ra.u_sccm:.3f} {rb.sccm:>14.2f} +- {rb.u_sccm:.2f}")

    df, ra, rb = cases[0.0]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    ax[0].plot(df.time_s / 60, (df.pressure_pa - df.pressure_pa.iloc[0]) / 100, color=GREY, lw=1)
    ax[0].set_xlabel("tiempo (min)")
    ax[0].set_ylabel("presion - presion inicial (mbar)")
    ax[0].set_title("Parece una fuga", loc="left", fontsize=10, color=INK)
    ax[1].plot(df.time_s / 60, df.temp_k - 273.15, color=BLUE, lw=1)
    ax[1].set_xlabel("tiempo (min)")
    ax[1].set_ylabel("temperatura del gas (C)")
    ax[1].set_title("pero el gas se enfria", loc="left", fontsize=10, color=INK)
    names = ["solo\npresion", "masa con\nT medida", "fuga\nreal"]
    vals = [rb.sccm, ra.sccm, 0.0]
    ax[2].bar(names, vals, color=[GREY, BLUE, INK], width=0.55)
    for i, v in enumerate(vals):
        ax[2].text(i, v + 0.3, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    ax[2].set_ylabel("fuga estimada (sccm)")
    ax[2].set_ylim(-1, max(vals) * 1.15)
    ax[2].set_title("Fuga real = 0", loc="left", fontsize=10, color=INK)
    for x in ax:
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
        x.grid(True, color="#d9d9d9", lw=0.6, axis="y")
        x.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(f"\nFigura: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
