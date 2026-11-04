# lfd_helper.py — physics and carbonate-chemistry helpers used by the LFD model.
#
# Licensed under the MIT License. Copyright (c) Actea Earth, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Note: the proprietary Lagrangian Flux Decomposition model that uses these
# helpers (lfd_model.ipynb / lfd_main_model.ipynb) is licensed separately under
# the Actea Research Source License (ARSL) v1.0 — see LICENSE.

import numpy as np
import pandas as pd


def safe_divide(
    numer: np.ndarray | pd.Series,
    denom: np.ndarray | pd.Series,
    default: float = np.nan,
) -> np.ndarray:
    numer = np.asarray(numer, dtype=np.float64)
    denom = np.asarray(denom, dtype=np.float64)

    out = np.full_like(numer, default, dtype=np.float64)
    mask = np.isfinite(denom) & (np.abs(denom) > 0)
    out[mask] = numer[mask] / denom[mask]
    return out


# -----------------------------------------------------------------------------
# Constants / units
# -----------------------------------------------------------------------------

PA_PER_ATM = 101325.0
PA_PER_UATM = PA_PER_ATM * 1e-6
UATM_PER_PA = 1.0 / PA_PER_UATM


def pa_to_uatm(x: pd.Series | np.ndarray | float) -> np.ndarray:
    return np.asarray(x, dtype=np.float64) * UATM_PER_PA


def uatm_to_pa(x: pd.Series | np.ndarray | float) -> np.ndarray:
    return np.asarray(x, dtype=np.float64) * PA_PER_UATM


# -----------------------------------------------------------------------------
# Physics helpers
# -----------------------------------------------------------------------------

def celsius_to_kelvin(t: np.ndarray) -> np.ndarray:
    return np.asarray(t, dtype=np.float64) + 273.15


def asf_sc(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    return (
        2116.8
        - 136.25 * t
        + 4.7353 * t**2
        - 0.092307 * t**3
        + 0.0007555 * t**4
    )


def asf_k0_for_flux(T_kelvin: np.ndarray, S: np.ndarray) -> np.ndarray:
    T_kelvin = np.asarray(T_kelvin, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    return np.exp(
        -58.0931
        + 90.5069 * (100.0 / T_kelvin)
        + 22.2940 * np.log(T_kelvin / 100.0)
        + S * (0.027766 - 0.025888 * (T_kelvin / 100.0) + 0.0050578 * (T_kelvin / 100.0) ** 2)
    ) / 0.001 / 1_000_000.0


def wind_squared(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return u * u + v * v


def asf_flux_eq_5(
    t_celsius: np.ndarray,
    s_psu: np.ndarray,
    u2: np.ndarray,
    pco2water_uatm: np.ndarray,
    pco2air_uatm: np.ndarray,
) -> np.ndarray:
    a = 0.275992116140911
    conv = 0.01 / (1.0 / (24.0 * 365.0))
    return (
        a
        * conv
        * np.asarray(u2, dtype=np.float64)
        * np.power(asf_sc(t_celsius) / 660.0, -0.5)
        * asf_k0_for_flux(celsius_to_kelvin(t_celsius), s_psu)
        * (
            np.asarray(pco2water_uatm, dtype=np.float64)
            - np.asarray(pco2air_uatm, dtype=np.float64)
        )
    )


def cell_area(lat_deg: np.ndarray) -> np.ndarray:
    lat_deg = np.asarray(lat_deg, dtype=np.float64)
    return 85863275.8 * np.cos(lat_deg * np.pi / 180.0)


# -----------------------------------------------------------------------------
# Carbonate chemistry (closed form, no external solver)
# -----------------------------------------------------------------------------
#
# Surface (zero gauge pressure) carbonate system from total alkalinity (TA) and
# DIC, both in umol/kg, written out here so the model has no dependency on an
# external carbonate package. This is the same closed-form calculation as the
# reference LFD implementation:
#
#   1. [H+] (total scale) from TA and DIC, using carbonate + borate alkalinity
#      only. That is a cubic in [H+]; we take the analytical root estimate of
#      Munhoven (2013, "SolveSAPHE", GMD 6, 1367-1388, doi:10.5194/gmd-6-1367-2013)
#      without iterative refinement.
#   2. Carbonate alkalinity = TA - water alkalinity - borate alkalinity at that
#      [H+], then DIC and aqueous CO2 from the carbonic-acid speciation.
#   3. pCO2 = [CO2*] / K0 (fCO2 is used for pCO2, a ~0.3% difference that largely
#      cancels in the perturbed-minus-baseline delta).
#
# Constants: K0 Weiss (1974); K1, K2 Lueker et al. (2000); KB Dickson (1990);
# KW Millero (1995), converted to the total scale with KSO4 Dickson (1990) and
# KF Dickson & Riley (1979); total borate Uppstrom (1974).

UATM_PER_PA_CARB = 9.86923  # umol/mol per Pa, as used by the reference implementation


def _carbonate_constants(thetao: np.ndarray, so: np.ndarray) -> dict[str, np.ndarray]:
    t = np.asarray(thetao, dtype=np.float64)
    s = np.asarray(so, dtype=np.float64)
    tk = t + 273.15
    lntk = np.log(tk)
    sqs = np.sqrt(s)
    tk100 = tk / 100.0

    k0 = np.exp(-60.2409 + 93.4517 / tk100 + 23.3585 * np.log(tk100)
                + s * (0.023517 - 0.023656 * tk100 + 0.0047036 * tk100 * tk100))
    k1 = 10.0 ** (-(3633.86 / tk - 61.2172 + 9.6777 * lntk - 0.011555 * s + 0.0001152 * s * s))
    k2 = 10.0 ** (-(471.78 / tk + 25.929 - 3.16967 * lntk - 0.01781 * s + 0.0001122 * s * s))
    kb = np.exp((-8966.9 - 2890.53 * sqs - 77.942 * s + 1.728 * sqs * s - 0.0996 * s * s) / tk
                + 148.0248 + 137.1942 * sqs + 1.62142 * s
                + (-24.4344 - 25.085 * sqs - 0.2474 * s) * lntk
                + 0.053105 * sqs * tk)

    ionic = 19.924 * s / (1000.0 - 1.005 * s)
    kso4 = np.exp(-4276.1 / tk + 141.328 - 23.093 * lntk
                  + (-13856.0 / tk + 324.57 - 47.986 * lntk) * np.sqrt(ionic)
                  + (35474.0 / tk - 771.54 + 114.723 * lntk) * ionic
                  - 2698.0 / tk * np.sqrt(ionic) * ionic
                  + 1776.0 / tk * ionic * ionic) * (1.0 - 0.001005 * s)
    kf = np.exp(1590.2 / tk - 12.641 + 1.525 * np.sqrt(ionic)) * (1.0 - 0.001005 * s)
    tso4 = 0.14 / 96.062 * s / 1.80655
    tf = 0.000067 / 18.998 * s / 1.80655
    free_to_total = (1.0 + tso4 / kso4) / (1.0 + tso4 / kso4 + tf / kf)
    kw = np.exp(148.9802 - 13847.26 / tk - 23.6521 * lntk
                + (-5.977 + 118.67 / tk + 1.0495 * lntk) * sqs
                - 0.01615 * s) * free_to_total

    tb = 0.0004157 * s / 35.0 * 1_000_000.0  # total borate, umol/kg
    return {"k0": k0, "k1": k1, "k2": k2, "kb": kb, "kw": kw, "tb": tb}


def _h_from_ta_dic(c: dict[str, np.ndarray], talk: np.ndarray, dic: np.ndarray) -> np.ndarray:
    """[H+] (mol/kg, total scale) from TA and DIC (umol/kg): Munhoven (2013) root estimate."""
    k1, k2, kb, tb = c["k1"], c["k2"], c["kb"], c["tb"]
    g2 = kb * (1.0 - tb / talk) + k1 * (1.0 - dic / talk)
    g1 = k1 * (kb * (1.0 - tb / talk - dic / talk) + k2 * (1.0 - 2.0 * dic / talk))
    g0 = k1 * k2 * kb * (1.0 - (2.0 * dic + tb) / talk)
    disc = np.sqrt(g2 * g2 - 3.0 * g1)
    h_min = np.where(g2 < 0, (disc - g2) / 3.0, -g1 / (g2 + disc))
    p_min = h_min ** 3 + h_min ** 2 * g2 + h_min * g1 + g0
    return h_min + np.sqrt(-p_min / disc)


def _ph_pco2_pa(c: dict[str, np.ndarray], talk: np.ndarray, dic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k0, k1, k2, kb, kw, tb = c["k0"], c["k1"], c["k2"], c["kb"], c["kw"], c["tb"]
    h = _h_from_ta_dic(c, talk, dic)
    alk_c = talk - 1_000_000.0 * (kw / h) - tb * kb / (kb + h)
    denom = h * h + k1 * h + k1 * k2
    tc = alk_c * denom / (k1 * (h + 2.0 * k2))
    co2_aq = tc * h * h / denom                      # umol/kg
    pco2_pa = co2_aq / k0 / UATM_PER_PA_CARB         # uatm -> Pa
    return -np.log10(h), pco2_pa


def carbonate_approx_solver(
    thetao: np.ndarray,
    so: np.ndarray,
    talk: np.ndarray,
    dic: np.ndarray,
    talk2: np.ndarray,
    dic2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Perturbed-minus-baseline pCO2 and pH. Inputs in degC, PSU, umol/kg.

    Returns (delta_pco2_uatm, delta_pco2_pa, delta_ph, debug_frame).
    """
    c = _carbonate_constants(thetao, so)
    f = lambda x: np.asarray(x, dtype=np.float64)
    ph_base, pco2_base = _ph_pco2_pa(c, f(talk), f(dic))
    ph_pert, pco2_pert = _ph_pco2_pa(c, f(talk2), f(dic2))

    delta_pco2_pa = pco2_pert - pco2_base
    delta_pco2_uatm = delta_pco2_pa * UATM_PER_PA_CARB
    delta_ph = ph_pert - ph_base

    debug = pd.DataFrame(
        {
            "carbonate_solver_py": ["carbonate_approx"] * len(delta_ph),
            "delta_pco2_py_pa": delta_pco2_pa,
            "delta_pco2_py_uatm": delta_pco2_uatm,
            "delta_ph_py": delta_ph,
        }
    )
    return delta_pco2_uatm, delta_pco2_pa, delta_ph, debug


def run_carbonate_solver(
    carbonate_solver: str,
    thetao: np.ndarray,
    so: np.ndarray,
    talk: np.ndarray,
    dic: np.ndarray,
    talk2: np.ndarray,
    dic2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    if carbonate_solver == "carbonate_approx":
        return carbonate_approx_solver(thetao, so, talk, dic, talk2, dic2)
    raise ValueError(f"carbonate_solver must be 'carbonate_approx' (got {carbonate_solver!r})")
