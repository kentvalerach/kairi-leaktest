"""Dashboard of kairi-leaktest: pressure-decay leak testing with real-gas mass.

Run from the repository root:
    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py

Tab 1 simulates a test (known leak + thermal transient) so you can see why
pressure alone mimics a leak. Tab 2 analyses your own CSV. Tab 3 gives
detectability numbers. Simulated and physical models only; nothing is sent
anywhere.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kairi_leaktest import leak  # noqa: E402
from kairi_leaktest.gas import gas_mass, sccm_to_mdot  # noqa: E402
from kairi_leaktest.simulate import simulate_decay  # noqa: E402

FLUIDS = ["Nitrogen", "Air", "Helium", "Argon"]
P_UNITS = {"Pa": 1.0, "kPa": 1e3, "mbar": 1e2, "bar": 1e5, "psi": 6894.757293168}
INK, GREY, BLUE, ORANGE = "#222222", "#8a8a8a", "#2a6fb0", "#d9731a"
VERDICT_EN = {"PASS": "PASS", "FAIL": "FAIL", "INCONCLUSIVO": "INCONCLUSIVE"}

st.set_page_config(page_title="kairi-leaktest", layout="wide")


def verdict_en(res, limit, k):
    return VERDICT_EN[leak.verdict(res, limit, k)]


def make_figure(t, P, T, V, fluid, skip_s, ref, true_sccm=None):
    """Three stacked panels: pressure change, gas temperature, mass change."""
    m_T = gas_mass(V, T, P, fluid)
    m_fix = gas_mass(V, np.full_like(T, T[0]), P, fluid)
    tm = (t - t[0]) / 60.0
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 7), sharex=True)
    ax[0].plot(tm, (P - P[0]) / 100.0, color=BLUE, lw=1.2)
    ax[0].set_ylabel("Pressure change (mbar)")
    ax[1].plot(tm, T - 273.15, color=GREY, lw=1.2)
    ax[1].set_ylabel("Gas temperature (°C)")
    ax[2].plot(tm, (m_fix - m_fix[0]) * 1e6, color=ORANGE, lw=1.2,
               label="pressure only (T fixed)")
    ax[2].plot(tm, (m_T - m_T[0]) * 1e6, color=INK, lw=1.4, label="mass with measured T")
    if true_sccm is not None:
        ax[2].plot(tm, -sccm_to_mdot(true_sccm, fluid, ref) * (t - t[0]) * 1e6,
                   color=INK, lw=1, ls="--", label="true leak")
    ax[2].set_ylabel("Mass change (mg)")
    ax[2].set_xlabel("Time (min)")
    ax[2].legend(frameon=False, fontsize=8, loc="best")
    if skip_s > 0:
        for a in ax:
            a.axvspan(0, skip_s / 60.0, color=GREY, alpha=0.12, lw=0)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", lw=0.4, alpha=0.4)
    fig.tight_layout()
    return fig


def show_results(t, P, T, V, fluid, skip_s, ref, limit, k, u_v_rel, true_sccm=None):
    try:
        res, naive = leak.analyze_decay(t, P, T, V, fluid, skip_s=skip_s, ref=ref,
                                        u_V_rel=u_v_rel)
    except ValueError as e:
        st.error(str(e))
        return
    c = st.columns(3 if true_sccm is not None else 2)
    i = 0
    if true_sccm is not None:
        c[0].metric("True leak (simulated)", f"{true_sccm:.3f} sccm")
        i = 1
    c[i].metric("Mass with measured T", f"{res.sccm:.3f} ± {res.u_sccm:.3f} sccm",
                help="Linear fit of gas mass against time; ± is the statistical "
                     "standard error (plus volume uncertainty if set).")
    c[i + 1].metric("Pressure only (T fixed)", f"{naive.sccm:.3f} ± {naive.u_sccm:.3f} sccm",
                    help="What you get if the gas temperature is assumed constant.")
    v1, v2 = verdict_en(res, limit, k), verdict_en(naive, limit, k)
    st.write(f"**Verdict against {limit:g} sccm (k = {k:g}):** "
             f"mass with T → **{v1}**; pressure only → **{v2}**.")
    st.caption(f"{res.n_points} points, window {res.t_span_s:.0f} s. "
               f"sccm referred to {ref[0] - 273.15:.0f} °C, {ref[1]:.0f} Pa. "
               "Uncertainty excludes sensor calibration offsets and temperature gradients.")
    fig = make_figure(t, P, T, V, fluid, skip_s, ref, true_sccm)
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def cached_sim(V, fluid, P0, T_amb, dT0, tau, leak_sccm, dur, sP, sT, seed, ref):
    return simulate_decay(V, fluid, P0, T_amb, dT0_K=dT0, tau_T_s=tau, leak_sccm=leak_sccm,
                          duration_s=dur, dt_s=1.0, sigma_P_Pa=sP, sigma_T_K=sT,
                          ref=ref, seed=seed)


st.title("kairi-leaktest")
st.write("Pressure-decay leak testing with **real-gas mass** `m = V·ρ(T, P)` (CoolProp). "
         "After filling, the gas cools and the pressure falls; that looks like a leak. "
         "The mass changes only if gas leaves.")

with st.sidebar:
    st.header("Setup")
    fluid = st.selectbox("Gas", FLUIDS)
    V_l = st.number_input("Volume (l)", 0.1, 10000.0, 10.0, step=1.0)
    ref_c = st.selectbox("sccm reference temperature", [0, 20], index=0,
                         format_func=lambda x: f"{x} °C")
    limit = st.number_input("Leak limit (sccm)", 0.001, 1000.0, 1.0, format="%.3f")
    k = st.slider("Coverage factor k", 1.0, 3.0, 2.0, 0.5)
    skip_s = st.slider("Discard initial transient (s)", 0, 1800, 300, 30)
    u_v = st.number_input("Volume uncertainty (relative, %)", 0.0, 20.0, 0.0, step=0.5) / 100.0

V = V_l / 1000.0
ref = (ref_c + 273.15, 101325.0)

tab1, tab2, tab3 = st.tabs(["Simulator", "Your CSV", "Detectability"])

with tab1:
    st.subheader("Simulated test with a known leak")
    a, b = st.columns(2)
    with a:
        P0_bar = st.slider("Start pressure (bar abs)", 1.5, 20.0, 6.0, 0.5)
        T_amb_c = st.slider("Ambient temperature (°C)", 5.0, 35.0, 20.0, 0.5)
        dT0 = st.slider("Gas warmer than ambient at fill (K)", 0.0, 10.0, 3.0, 0.5)
        tau = st.slider("Cooling time constant (s)", 60, 3600, 600, 30)
    with b:
        leak_true = st.slider("True leak (sccm)", 0.0, 5.0, 0.0, 0.05)
        dur = st.slider("Duration (s)", 600, 7200, 1800, 60)
        sP = st.slider("Pressure noise σ (Pa)", 0.0, 50.0, 5.0, 1.0)
        sT = st.slider("Temperature noise σ (K)", 0.0, 0.2, 0.02, 0.01)
        seed = st.number_input("Random seed", 0, 9999, 1)
    df = cached_sim(V, fluid, P0_bar * 1e5, T_amb_c + 273.15, dT0, float(tau), leak_true,
                    float(dur), sP, sT, int(seed), ref)
    show_results(df.time_s.to_numpy(), df.pressure_pa.to_numpy(), df.temp_k.to_numpy(),
                 V, fluid, float(skip_s), ref, limit, k, u_v, true_sccm=leak_true)
    st.caption("Try: true leak 0 and gas 3 K warmer. Pressure alone reports a leak; "
               "the mass does not. Then set the warm-up to 0 K and compare.")

with tab2:
    st.subheader("Analyse your own test")
    st.write("CSV with time (s), pressure and the **gas** temperature (not only ambient). "
             "The app does not keep the file, but on a hosted copy it is sent to the host: "
             "do not upload confidential data there; run the app locally for those.")
    up = st.file_uploader("CSV file", type=["csv", "txt"])
    c1, c2 = st.columns(2)
    sep = c1.selectbox("Separator", [",", ";", "\t"], format_func=lambda s: {"\t": "tab"}.get(s, s))
    dec = c2.selectbox("Decimal", [".", ","])
    if up is not None:
        try:
            raw = pd.read_csv(up, sep=sep, decimal=dec)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")
            raw = None
        if raw is not None and raw.shape[1] >= 3:
            cols = list(raw.columns)
            d1, d2, d3 = st.columns(3)
            tc = d1.selectbox("Time column (s)", cols, index=0)
            pc = d2.selectbox("Pressure column", cols, index=min(1, len(cols) - 1))
            tcc = d3.selectbox("Gas temperature column", cols, index=min(2, len(cols) - 1))
            e1, e2, e3 = st.columns(3)
            pu = e1.selectbox("Pressure unit", list(P_UNITS), index=3)
            gauge = e2.checkbox("Pressure is gauge (add 101325 Pa)", value=False)
            tu = e3.selectbox("Temperature unit", ["°C", "K"])
            try:
                t = raw[tc].to_numpy(float)
                P = raw[pc].to_numpy(float) * P_UNITS[pu] + (101325.0 if gauge else 0.0)
                T = raw[tcc].to_numpy(float) + (273.15 if tu == "°C" else 0.0)
                ok = np.isfinite(t) & np.isfinite(P) & np.isfinite(T)
                if ok.sum() < ok.size:
                    st.warning(f"{ok.size - ok.sum()} rows with missing values were dropped.")
                t, P, T = t[ok], P[ok], T[ok]
                if np.any(np.diff(t) <= 0):
                    st.error("Time must increase strictly.")
                elif not (200 < T.min() and T.max() < 400 and P.min() > 0):
                    st.error("Temperatures or pressures look wrong; check units "
                             "(K vs °C, gauge vs absolute).")
                else:
                    show_results(t, P, T, V, fluid, float(skip_s), ref, limit, k, u_v)
            except ValueError as e:
                st.error(f"Columns must be numeric: {e}")
        elif raw is not None:
            st.error("The file needs at least 3 columns. Check separator and decimal.")
    else:
        st.info("Upload a file to start. The settings on the left (gas, volume, limit, "
                "transient to discard) apply here too.")

with tab3:
    st.subheader("What can this setup resolve?")
    P_bar = st.number_input("Test pressure (bar abs)", 1.1, 50.0, 6.0, step=0.5)
    T_c = st.number_input("Gas temperature (°C)", -20.0, 80.0, 20.0, step=1.0)
    dP_min = st.number_input("Smallest pressure drop you trust (Pa)", 0.1, 5000.0, 50.0)
    dt_min = st.number_input("Test length (min)", 1.0, 600.0, 30.0)
    Pp, Tk = P_bar * 1e5, T_c + 273.15
    mdl = leak.min_detectable_leak(V, Tk, Pp, fluid, dP_min, dt_min * 60.0, ref)
    st.metric("Smallest leak that drops the pressure by that amount", f"{mdl:.4f} sccm")
    tt = leak.time_to_resolve(V, Tk, Pp, fluid, limit, dP_min, ref)
    st.metric(f"Time for a leak of {limit:g} sccm to drop it", f"{tt / 60:.1f} min")
    st.caption("Constant temperature assumed. A thermal transient larger than this "
               "pressure change hides the leak unless the gas temperature is measured.")
