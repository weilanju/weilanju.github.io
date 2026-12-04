#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
reproduce_paper_extra.py -- the tables that reproduce_paper.py does not cover.

reproduce_paper.py rebuilds Table 1, Table 5, Section 4.1, Table 6 Panel B and
Section 5.  This script rebuilds the rest of the empirical content:

  * Table 3 Panel A  empirical stylized facts of the 40 listed AI equities
  * Table 2 Panel A  four-agent out-of-sample forecast + blind baselines (re-runs src/)
  * Table 2 Panel B  lead-lag / earnings-drift / volatility-spillover battery
  * Table 4          networked ABM ablation over a_net (re-runs supply_chain_abm.run_sc)
  * Table 6 Panel A  BH-FDR over the five empirical channels
  * Table 7          asynchronous updating schedules on the tradable LCC

  python reproduce_paper_extra.py --db  <ai_infra_2022_2026_v3_data.db> --out outputs
  python reproduce_paper_extra.py --csv <extracted package dir>          --out outputs

Determinism: neighbour iteration is always sorted(), argsort uses kind="stable",
and every random stream has a fixed seed.
"""
import argparse
import bisect
import json
import math
import os
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reproduce_paper import (Data, t_plain, t_clustered, p_from_t,  # noqa: E402
                             START, END, SUPPLY_TYPES)

NL = chr(10)
_BS = chr(92)
TEST_END = pd.Timestamp("2025-12-31")
# The source event text is Chinese ("EPS actual X; expected Y"); the pattern is
# assembled from chr(92) so the file itself contains no escape characters.
EPS_PAT = re.compile(
    "EPS" + _BS + "s*" + "实际" + _BS + "s*" + _BS + "$?" + _BS + "s*"
    + "([-+]?" + _BS + "d*" + _BS + ".?" + _BS + "d+)" + _BS + "s*"
    + "[;；]" + _BS + "s*" + "预期" + _BS + "s*" + _BS + "$?" + _BS + "s*"
    + "([-+]?" + _BS + "d*" + _BS + ".?" + _BS + "d+)",
    re.IGNORECASE,
)

PAPER2 = {
    # Table 3 Panel A
    "T3A.stocks": 40, "T3A.days": 751, "T3A.obs": 28466,
    "T3A.pooled_kurt": 19.16, "T3A.median_kurt": 7.72,
    "T3A.min_kurt": 3.60, "T3A.max_kurt": 48.82,
    "T3A.absac1": 0.1894, "T3A.absac5": 0.1550, "T3A.absac10": 0.1290,
    "T3A.absac20": 0.1207, "T3A.rac1": -0.0158, "T3A.rac5": 0.0185,
    # Table 2 Panel A
    "T2A.ma7_mape": 4.160, "T2A.ma7_hit": 49.28,
    "T2A.lgbm_lag_mape": 2.331, "T2A.lgbm_lag_hit": 49.00,
    "T2A.four_agent_fit_mape": 2.323, "T2A.four_agent_fit_hit": 49.05,
    "T2A.public_only_mape": 2.316, "T2A.public_only_hit": 49.20,
    "T2A.naive_prev_close_mape": 2.317, "T2A.mean_abs_ret": 2.31,
    "T2A.events_nonzero_signal": 725, "T2A.median_active_days": 6,
    # Table 2 Panel B
    "T2B.daily_b": -0.005, "T2B.daily_t": -0.18, "T2B.daily_ic": -0.011,
    "T2B.monthly_b": 0.105, "T2B.monthly_t": 1.62, "T2B.monthly_town": 2.42,
    "T2B.earn_hit1": 54.3, "T2B.earn_hit5": 54.5, "T2B.earn_hit10": 62.2,
    "T2B.earn_ic1": 0.035, "T2B.earn_ic5": -0.000, "T2B.earn_ic10": -0.042,
    "T2B.vol_town": 12.87, "T2B.vol_tneigh": -0.73,
    "T2B.is_tsup": 2.40, "T2B.oos_bsup": -0.053, "T2B.oos_dic": -0.247,
    # Table 4
    "T4.a000.absac1": -0.001, "T4.a000.rac1": 0.086, "T4.a000.kurt": 2.35,
    "T4.a030.absac1": 0.037, "T4.a030.rac1": 0.179, "T4.a030.kurt": 2.25,
    "T4.a045.absac1": 0.139, "T4.a045.rac1": 0.517, "T4.a045.kurt": 2.18,
    "T4.a060.absac1": 0.316, "T4.a060.rac1": 0.845, "T4.a060.kurt": 2.08,
    "T4.a045_arb.rac1": 0.496,
    # Table 6 Panel A
    "T6A.p1": 1.0000, "T6A.q1": 1.0000,
    "T6A.p2": 0.1050, "T6A.q2": 0.1750,
    "T6A.p3": 0.8730, "T6A.q3": 1.0000,
    "T6A.p4": 0.0107, "T6A.q4": 0.0269,
    "T6A.p5": 3.7e-05, "T6A.q5": 0.00019,
    "T6A.p4_winsor": 0.006, "T6A.q4_winsor": 0.015,
    "T6A.sv_b": -0.0264, "T6A.sv_t": -4.13, "T6A.sv_N": 28383,
    # Table 3 Panel B (final paper: row 1 = deterministic mean-field HAM, degenerate;
    # row 2 = finite-agent Lux-Marchesi at N = 500)
    "T3B.ham_det.degenerate": 1, "T3B.ham_det.nonzero_ret": 0,
    "T3B.lux.kurt": 31.40, "T3B.lux.absac1": 0.1917, "T3B.lux.rac1": 0.0255,
    # Table 7
    "T7.nodes": 11, "T7.sync_ratio": 1.00,
    "T7.rr_fwd": 9.28, "T7.rr_rev": 9.38, "T7.rr_rnd": 9.75,
    "T7.batch": 3.77, "T7.dispersion_pct": 4.9,
}


# ----------------------------------------------------------------- helpers
def ols_clustered(y, X, cluster):
    """OLS with one-way cluster-robust SE (the released-code estimator)."""
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    y = np.asarray(y, float)
    XtX = X.T @ X
    b = np.linalg.solve(XtX, X.T @ y)
    e = y - X @ b
    k = X.shape[1]
    meat = np.zeros((k, k))
    cl = np.asarray(cluster)
    for g in np.unique(cl):
        m = cl == g
        sg = (X[m].T * e[m]).sum(axis=1)
        meat += np.outer(sg, sg)
    inv = np.linalg.solve(XtX, np.eye(k))
    V = inv @ meat @ inv
    se = np.sqrt(np.diag(V))
    return b, se, b / se


def ols_plain(X, y):
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    return np.linalg.solve(X.T @ X, X.T @ y)


def norm_p(t):
    """Two-sided normal-approximation p-value, exactly as in exp1_bh_fdr.py."""
    return math.erfc(abs(t) / math.sqrt(2.0))


def bh_fdr(pvals, alpha=0.05):
    m = len(pvals)
    order = np.argsort(pvals, kind="stable")
    ps = np.array(pvals, float)[order]
    thr = np.arange(1, m + 1) / m * alpha
    passed = ps <= thr
    reject = np.zeros(m, dtype=bool)
    if passed.any():
        k = int(np.max(np.where(passed)[0]))
        reject[order[:k + 1]] = True
    q = np.minimum(1.0, ps * m / np.arange(1, m + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q_full = np.zeros(m)
    q_full[order] = q
    return reject, q_full


def eps_surprise(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return 0.0
    m = EPS_PAT.search(str(s))
    if not m:
        return 0.0
    try:
        a = float(m.group(1)); e = float(m.group(2))
    except ValueError:
        return 0.0
    if e == 0:
        return 0.0
    v = np.clip((a - e) / abs(e), -1.0, 1.0)
    return float(v) if np.isfinite(v) else 0.0


def make_returns(px, window=None):
    q = px.copy()
    if window is not None:
        q = q[(q.trade_date >= window[0]) & (q.trade_date <= window[1])]
    q = q.sort_values(["security_id", "trade_date"])
    q["ret"] = q.groupby("security_id")["close"].pct_change()
    return q.dropna(subset=["ret"]).reset_index(drop=True)


def paper_tol(pv):
    """2% relative, widened to half of the last digit the paper prints."""
    s = repr(float(pv))
    rel = abs(pv) * 0.02
    if pv == 0:
        return 0.005
    if "e" in s or "E" in s:
        return rel
    if "." in s:
        dec = len(s.split(".")[1])
        return max(rel, 0.5 * 10 ** (-dec))
    return max(rel, 0.5)


def close_enough(pv, cv):
    if pv is None or cv is None:
        return None
    if isinstance(pv, int) and not isinstance(pv, bool):
        return cv == pv
    if isinstance(cv, bool) or not isinstance(cv, (int, float)):
        return None
    if not (np.isfinite(pv) and np.isfinite(cv)):
        return None
    return abs(pv - cv) <= paper_tol(pv)


class Ctx:
    pass


def load_core(D):
    c = Ctx()
    sec = D.table("securities")
    comp_sec = sec[sec.asset_role == "company"].copy()
    c.comp_sec = comp_sec
    c.sec2comp = dict(zip(comp_sec.security_id, comp_sec.company_id))
    c.comp2sec = {v: k for k, v in c.sec2comp.items()}
    c.listed = sorted(set(c.sec2comp.values()))
    c.listed_set = set(c.listed)
    c.rel = D.table("relations")
    px = D.table("prices_daily", ["security_id", "trade_date", "close", "volume"])
    px = px[px.security_id.isin(comp_sec.security_id)].copy()
    px["trade_date"] = pd.to_datetime(px["trade_date"])
    c.px_raw = px
    c.px = make_returns(px, None)
    c.pxw = make_returns(px, (START, END))
    c.pxw["company_id"] = c.pxw.security_id.map(c.sec2comp)
    c.px["company_id"] = c.px.security_id.map(c.sec2comp)
    return c


# ------------------------------------------------------- Table 3 Panel A
def t3a(c, R, NOTES):
    p = c.pxw
    pool = p["ret"].values
    R["T3A.stocks"] = int(p.security_id.nunique())
    R["T3A.days"] = int(p.trade_date.nunique())
    R["T3A.obs"] = int(len(pool))
    s = pd.Series(pool)
    R["T3A.pooled_kurt"] = float(s.kurtosis())
    per = p.groupby("security_id")["ret"].agg(kurt=lambda x: x.kurtosis())
    R["T3A.median_kurt"] = float(per.median())
    R["T3A.min_kurt"] = float(per.min())
    R["T3A.max_kurt"] = float(per.max())
    sa = pd.Series(np.abs(pool))
    for lag, key in [(1, "T3A.absac1"), (5, "T3A.absac5"), (10, "T3A.absac10"), (20, "T3A.absac20")]:
        R[key] = float(sa.autocorr(lag))
    R["T3A.rac1"] = float(s.autocorr(1))
    R["T3A.rac5"] = float(s.autocorr(5))
    q = c.px[(c.px.trade_date >= START) & (c.px.trade_date <= END)]
    R["T3A.obs_fullhist_variant"] = int(len(q))
    R["T3A.pooled_kurt_fullhist_variant"] = float(pd.Series(q["ret"].values).kurtosis())


# ------------------------------------------------------- Table 2 Panel B
def build_neighbors_signed(rel, listed_set):
    ns = defaultdict(dict)
    for r in rel.itertuples():
        s = -1.0 if r.relation_type == "competition" else 1.0
        a, b = r.from_company_id, r.to_company_id
        ns[a][b] = min(ns[a].get(b, 1.0), s)
        ns[b][a] = min(ns[b].get(a, 1.0), s)
    return {k: {n: s for n, s in v.items() if n in listed_set} for k, v in ns.items() if k in listed_set}


def t2b_daily_monthly(c, R, NOTES):
    nb = build_neighbors_signed(c.rel, c.listed_set)
    d = c.pxw[["company_id", "trade_date", "ret"]].copy()
    d["ret_fwd"] = d.groupby("company_id")["ret"].shift(-1)
    rmap = {(r.company_id, r.trade_date): r.ret for r in d.itertuples()}

    def nb_mean(row, signed):
        vals = []
        for n, s in sorted(nb.get(row.company_id, {}).items()):
            v = rmap.get((n, row.trade_date))
            if v is not None and np.isfinite(v):
                vals.append(s * v if signed else v)
        return float(np.mean(vals)) if vals else np.nan

    d["nb_ret"] = [nb_mean(r, False) for r in d.itertuples()]
    d["nb_ret_signed"] = [nb_mean(r, True) for r in d.itertuples()]

    sub = d.dropna(subset=["ret", "ret_fwd", "nb_ret"])
    b, se, t = ols_clustered(sub.ret_fwd.values, sub[["ret", "nb_ret"]].values,
                             sub.trade_date.values)
    R["T2B.daily_b"] = float(b[2]); R["T2B.daily_t"] = float(t[2])
    R["T2B.daily_bown"] = float(b[1]); R["T2B.daily_town"] = float(t[1])
    R["T2B.daily_ic"] = float(np.corrcoef(sub.nb_ret.values, sub.ret_fwd.values)[0, 1])
    R["T2B.daily_hit"] = float(np.mean(np.sign(sub.nb_ret.values) == np.sign(sub.ret_fwd.values)) * 100)
    R["T2B.daily_N"] = int(len(sub))

    ss = d.dropna(subset=["ret", "ret_fwd", "nb_ret_signed"])
    bs, _, ts = ols_clustered(ss.ret_fwd.values, ss[["ret", "nb_ret_signed"]].values,
                              ss.trade_date.values)
    R["T2B.daily_signed_b"] = float(bs[2]); R["T2B.daily_signed_t"] = float(ts[2])

    d["ym"] = d.trade_date.dt.to_period("M")
    mret = (d.groupby(["company_id", "ym"])["ret"]
            .agg(lambda x: float((1 + x).prod() - 1)).reset_index()
            .sort_values(["company_id", "ym"]).reset_index(drop=True))
    mret["ret_fwd"] = mret.groupby("company_id")["ret"].shift(-1)
    look = {(r.company_id, r.ym): r.ret for r in mret.itertuples()}

    def nb_m(row, signed):
        vals = []
        for n, s in sorted(nb.get(row.company_id, {}).items()):
            v = look.get((n, row.ym))
            if v is not None and np.isfinite(v):
                vals.append(s * v if signed else v)
        return float(np.mean(vals)) if vals else np.nan

    mret["nb_ret"] = [nb_m(r, False) for r in mret.itertuples()]
    mret["nb_ret_signed"] = [nb_m(r, True) for r in mret.itertuples()]
    md = mret.dropna(subset=["ret", "ret_fwd", "nb_ret"])
    b, se, t = ols_clustered(md.ret_fwd.values, md[["ret", "nb_ret"]].values,
                             md.ym.astype(str).values)
    R["T2B.monthly_b"] = float(b[2]); R["T2B.monthly_t"] = float(t[2])
    R["T2B.monthly_bown"] = float(b[1]); R["T2B.monthly_town"] = float(t[1])
    R["T2B.monthly_ic"] = float(np.corrcoef(md.nb_ret.values, md.ret_fwd.values)[0, 1])
    R["T2B.monthly_N"] = int(len(md))
    R["T2B.monthly_firms"] = int(md.company_id.nunique())
    R["T2B.monthly_months"] = int(md.ym.nunique())

    mds = mret.dropna(subset=["ret", "ret_fwd", "nb_ret_signed"])
    bs, _, ts = ols_clustered(mds.ret_fwd.values, mds[["ret", "nb_ret_signed"]].values,
                              mds.ym.astype(str).values)
    R["T2B.monthly_signed_b"] = float(bs[2]); R["T2B.monthly_signed_t"] = float(ts[2])


def t2b_info(c, R, NOTES):
    p = c.pxw.copy()
    p["abs_ret"] = p["ret"].abs()
    p["ym"] = p.trade_date.dt.to_period("M")

    undirected = defaultdict(set)
    suppliers_of = defaultdict(set)
    customers_of = defaultdict(set)
    for r in c.rel.itertuples():
        a, b, rt = r.from_company_id, r.to_company_id, r.relation_type
        if rt == "competition":
            continue
        undirected[a].add(b); undirected[b].add(a)
        if rt in SUPPLY_TYPES:
            customers_of[a].add(b)
            suppliers_of[b].add(a)
    undirected = {k: {n for n in v if n in c.listed_set} for k, v in undirected.items() if k in c.listed_set}
    suppliers_of = {k: {n for n in v if n in c.listed_set} for k, v in suppliers_of.items() if k in c.listed_set}
    customers_of = {k: {n for n in v if n in c.listed_set} for k, v in customers_of.items() if k in c.listed_set}

    abs_map = {(r.company_id, r.trade_date): r.abs_ret for r in p.itertuples()}
    d = p[["company_id", "trade_date", "abs_ret"]].dropna().copy()

    def nb_abs(row):
        vals = [abs_map.get((n, row.trade_date)) for n in sorted(undirected.get(row.company_id, set()))]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(vals)) if vals else np.nan

    d["nb_abs"] = [nb_abs(r) for r in d.itertuples()]
    d["abs_fwd"] = d.groupby("company_id")["abs_ret"].shift(-1)
    d = d.dropna(subset=["abs_ret", "nb_abs", "abs_fwd"])
    b, se, t = ols_clustered(d.abs_fwd.values, d[["abs_ret", "nb_abs"]].values, d.trade_date.values)
    R["T2B.vol_bown"] = float(b[1]); R["T2B.vol_town"] = float(t[1])
    R["T2B.vol_bneigh"] = float(b[2]); R["T2B.vol_tneigh"] = float(t[2])
    R["T2B.vol_N"] = int(len(d))

    mret = (p.groupby(["company_id", "ym"])["ret"]
            .agg(lambda x: float((1 + x).prod() - 1)).reset_index()
            .sort_values(["company_id", "ym"]).reset_index(drop=True))
    mret["ret_fwd"] = mret.groupby("company_id")["ret"].shift(-1)
    look = {(r.company_id, r.ym): r.ret for r in mret.itertuples()}

    def agg_from(cid, ym, nset):
        vals = [look[(n, ym)] for n in sorted(nset.get(cid, set())) if (n, ym) in look]
        return float(np.mean(vals)) if vals else np.nan

    mret["customer_ret"] = [agg_from(r.company_id, r.ym, customers_of) for r in mret.itertuples()]
    mret["supplier_ret"] = [agg_from(r.company_id, r.ym, suppliers_of) for r in mret.itertuples()]

    d2 = mret.dropna(subset=["ret", "ret_fwd", "customer_ret"])
    b, se, t = ols_clustered(d2.ret_fwd.values, d2[["ret", "customer_ret"]].values, d2.ym.astype(str).values)
    R["T2B.cust_b"] = float(b[2]); R["T2B.cust_t"] = float(t[2]); R["T2B.cust_N"] = int(len(d2))

    d2b = mret.dropna(subset=["ret", "ret_fwd", "supplier_ret"])
    b, se, t = ols_clustered(d2b.ret_fwd.values, d2b[["ret", "supplier_ret"]].values, d2b.ym.astype(str).values)
    R["T2B.supp_b"] = float(b[2]); R["T2B.supp_t"] = float(t[2]); R["T2B.supp_N"] = int(len(d2b))

    mret["nb_ret"] = [agg_from(r.company_id, r.ym, undirected) for r in mret.itertuples()]
    deg = {k: len(v) for k, v in undirected.items()}
    mret["degree"] = mret.company_id.map(deg).fillna(0).astype(int)
    for label, mask in [("hub", mret.degree >= 2), ("spoke", mret.degree == 1)]:
        g = mret[mask].dropna(subset=["ret", "ret_fwd", "nb_ret"])
        if len(g) < 30:
            R["T2B.centrality_%s" % label] = None
            continue
        b, se, t = ols_clustered(g.ret_fwd.values, g[["ret", "nb_ret"]].values, g.ym.astype(str).values)
        R["T2B.centrality_%s_b" % label] = float(b[2])
        R["T2B.centrality_%s_t" % label] = float(t[2])
        R["T2B.centrality_%s_N" % label] = int(len(g))


def t2b_earnings(c, R, NOTES, D):
    ev = D.table("events", ["event_type", "fact_summary", "target_companies", "usable_from_trade_date"])
    ev["surprise"] = ev.fact_summary.apply(eps_surprise)
    ev["usable"] = pd.to_datetime(ev.usable_from_trade_date)
    earn = ev[(ev.event_type == "earnings") & (ev.surprise.abs() > 1e-12) & ev.usable.notna()]
    R["T2B.earn_events"] = int(len(earn))

    neigh = defaultdict(set)
    for r in c.rel.itertuples():
        if r.relation_type == "competition":
            continue
        neigh[r.from_company_id].add(r.to_company_id)
        neigh[r.to_company_id].add(r.from_company_id)
    neigh = {k: {n for n in v if n in c.listed_set} for k, v in neigh.items() if k in c.listed_set}

    p = c.px
    ret_lookup = {(r.security_id, r.trade_date): r.ret for r in p.itertuples()}
    date_list = {sid: sorted(g.trade_date.tolist()) for sid, g in p.groupby("security_id")}

    def fwd_ret(Y_sec, T, h):
        ds = date_list.get(Y_sec)
        if not ds:
            return None
        idx = bisect.bisect_right(ds, T)
        if idx + h > len(ds):
            return None
        cum = 1.0
        for dt in ds[idx:idx + h]:
            r = ret_lookup.get((Y_sec, dt))
            if r is None or not np.isfinite(r):
                return None
            cum *= (1.0 + r)
        return cum - 1.0

    def fwd_ret_left(Y_sec, T, h):
        """Variant: the window starts on the event day itself (bisect_left)."""
        ds = date_list.get(Y_sec)
        if not ds:
            return None
        idx = bisect.bisect_left(ds, T)
        if idx + h > len(ds):
            return None
        cum = 1.0
        for dt in ds[idx:idx + h]:
            r = ret_lookup.get((Y_sec, dt))
            if r is None or not np.isfinite(r):
                return None
            cum *= (1.0 + r)
        return cum - 1.0

    rows, rows_left = [], []
    for r in earn.itertuples():
        T = r.usable
        s = r.surprise
        for tok in str(r.target_companies).replace(",", ";").split(";"):
            X = tok.strip()
            if not X.startswith("C_"):
                continue
            for Y in sorted(neigh.get(X, set())):
                Ysec = c.comp2sec.get(Y)
                if not Ysec:
                    continue
                for h in (1, 5, 10):
                    cr = fwd_ret(Ysec, T, h)
                    if cr is not None:
                        rows.append((X, Y, h, s, cr))
                    cl = fwd_ret_left(Ysec, T, h)
                    if cl is not None:
                        rows_left.append((X, Y, h, s, cl))
    df = pd.DataFrame(rows, columns=["X", "Y", "h", "surprise", "fwd_ret"])
    dfl = pd.DataFrame(rows_left, columns=["X", "Y", "h", "surprise", "fwd_ret"])
    R["T2B.earn_pair_rows"] = int(len(df))
    for h in (1, 5, 10):
        sub = dfl[dfl.h == h]
        if sub.empty:
            continue
        R["T2B.earn_hit%d_Tincl" % h] = float(np.mean(np.sign(sub.surprise) == np.sign(sub.fwd_ret)) * 100)
        R["T2B.earn_ic%d_Tincl" % h] = float(np.corrcoef(sub.surprise, sub.fwd_ret)[0, 1])
        R["T2B.earn_n%d_Tincl" % h] = int(len(sub))
    for h in (1, 5, 10):
        sub = df[df.h == h]
        if sub.empty:
            continue
        R["T2B.earn_hit%d" % h] = float(np.mean(np.sign(sub.surprise) == np.sign(sub.fwd_ret)) * 100)
        R["T2B.earn_ic%d" % h] = float(np.corrcoef(sub.surprise, sub.fwd_ret)[0, 1])
        R["T2B.earn_ls%d" % h] = float(np.mean(np.sign(sub.surprise) * sub.fwd_ret) * 100)
        R["T2B.earn_n%d" % h] = int(len(sub))
        R["T2B.earn_uncond%d" % h] = float(np.mean(sub.fwd_ret) * 100)


def t2b_oos(c, R, NOTES):
    sup = defaultdict(set)
    for r in c.rel.itertuples():
        if r.relation_type in SUPPLY_TYPES:
            sup[r.to_company_id].add(r.from_company_id)
    sup = {k: {n for n in v if n in c.listed_set} for k, v in sup.items() if k in c.listed_set}

    p = c.pxw.copy()
    p["ym"] = p.trade_date.dt.to_period("M")
    mret = (p.groupby(["company_id", "ym"])["ret"]
            .agg(lambda x: float((1 + x).prod() - 1)).reset_index()
            .sort_values(["company_id", "ym"]).reset_index(drop=True))
    mret["ret_fwd"] = mret.groupby("company_id")["ret"].shift(-1)
    look = {(r.company_id, r.ym): r.ret for r in mret.itertuples()}

    def agg(row):
        vals = [look.get((n, row.ym)) for n in sorted(sup.get(row.company_id, set()))]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(vals)) if vals else np.nan

    mret["sup_ret"] = [agg(r) for r in mret.itertuples()]
    d = mret.dropna(subset=["ret", "ret_fwd", "sup_ret"])

    b, se, t = ols_clustered(d.ret_fwd.values, d[["ret", "sup_ret"]].values, d.ym.astype(str).values)
    R["T2B.is_bsup"] = float(b[2]); R["T2B.is_tsup"] = float(t[2]); R["T2B.is_N"] = int(len(d))

    te = d[d.ym >= pd.Period("2024-07", "M")]
    b2, se2, t2 = ols_clustered(te.ret_fwd.values, te[["ret", "sup_ret"]].values, te.ym.astype(str).values)
    R["T2B.oos_bsup"] = float(b2[2]); R["T2B.oos_tsup"] = float(t2[2]); R["T2B.oos_N"] = int(len(te))

    tr = d[d.ym <= pd.Period("2024-06", "M")]
    te = d[d.ym >= pd.Period("2024-07", "M")]
    b0 = ols_plain(tr[["ret"]].values, tr.ret_fwd.values)
    p0 = np.column_stack([np.ones(len(te)), te.ret.values]) @ b0
    b1 = ols_plain(tr[["ret", "sup_ret"]].values, tr.ret_fwd.values)
    p1 = np.column_stack([np.ones(len(te)), te.ret.values, te.sup_ret.values]) @ b1
    true = te.ret_fwd.values

    def metrics(pred):
        acc = float(np.mean(np.sign(pred) == np.sign(true)) * 100)
        ic = float(np.corrcoef(pred, true)[0, 1])
        pnl = float(np.mean(np.sign(pred) * true) * 100)
        return acc, ic, pnl

    R["T2B.train_bown"] = float(b1[1])
    R["T2B.train_bsup"] = float(b1[2])
    a0, i0, m0 = metrics(p0)
    a1, i1, m1 = metrics(p1)
    R["T2B.oos_acc0"] = a0; R["T2B.oos_ic0"] = i0
    R["T2B.oos_acc1"] = a1; R["T2B.oos_ic1"] = i1
    R["T2B.oos_dacc"] = a1 - a0
    R["T2B.oos_dic"] = i1 - i0
    R["T2B.oos_dpnl"] = m1 - m0


# ------------------------------------------------------- Table 2 Panel A
def table_dir(args, D):
    if args.csv:
        return os.path.join(args.csv, "tables")
    out = os.path.join(args.out, "_tmp_tables")
    os.makedirs(out, exist_ok=True)
    specs = {
        "prices_daily": ["security_id", "trade_date", "window", "open", "high", "low",
                         "close", "adj_close", "volume"],
        "securities": ["security_id", "company_id", "ticker", "asset_role"],
        "companies": ["company_id", "ticker", "company_name", "value_chain_segment", "sub_role"],
        "relations": None,
        "events": ["event_type", "fact_summary", "target_companies",
                   "usable_from_trade_date", "published_date"],
    }
    for name, cols in specs.items():
        path = os.path.join(out, name + ".csv")
        if os.path.exists(path):
            continue
        D.table(name, cols).to_csv(path, index=False)
    return out


def t2a(args, D, R, NOTES):
    sim_root = args.sim_root
    if not os.path.isdir(os.path.join(sim_root, "src")):
        NOTES.append("four-agent package not found at %s -- Table 2 Panel A skipped" % sim_root)
        return
    tdir = table_dir(args, D)
    sys.path.insert(0, sim_root)
    from src import config as cfg
    from src.data_load import (load_companies, load_relations, load_events, load_prices,
                               load_securities, build_universe, build_price_panel,
                               formal_dates, split_train_test)
    from src.graph import build_supply_graph, compute_bottleneck_scores, neighbors_undirected
    from src.info_packets import InfoPacketStore, build_public_event_rows, parse_event_signal
    from src.simulation import DaySimulator
    from src.baselines import (baseline_ma7, baseline_public_only, baseline_four_agent,
                               baseline_lgbm_lag, mape_pct)

    cfg.PRICES = Path(tdir, "prices_daily.csv")
    cfg.RELATIONS = Path(tdir, "relations.csv")
    cfg.EVENTS = Path(tdir, "events.csv")
    cfg.COMPANIES = Path(tdir, "companies.csv")
    cfg.SECURITIES = Path(tdir, "securities.csv")
    cfg.OUT_DIR = Path(args.out, "_sim_out")
    cfg.DATA_DIR = Path(args.out, "_sim_data")
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)

    companies = load_companies()
    relations = load_relations()
    G = build_supply_graph(companies, relations)
    R["T2A.graph_nodes"] = int(G.number_of_nodes())
    R["T2A.graph_edges"] = int(G.number_of_edges())
    neigh = neighbors_undirected(G)
    value_df = compute_bottleneck_scores(G)
    value_by_company = {r.company_id: float(r.z_bottleneck) for r in value_df.itertuples(index=False)}

    securities = load_securities()
    prices = load_prices()
    universe = build_universe(companies, securities)
    panel = build_price_panel(prices, universe)
    events = load_events()
    public_events = build_public_event_rows(events)
    store = InfoPacketStore(public_events, neigh, panel)

    dates = formal_dates(panel)
    train_dates, test_dates = split_train_test(dates)
    R["T2A.n_formal_days"] = len(dates)
    R["T2A.n_train_days"] = len(train_dates)
    R["T2A.n_test_days"] = len(test_dates)
    R["T2A.train_range"] = [str(train_dates[0].date()), str(train_dates[-1].date())]
    R["T2A.test_range"] = [str(test_dates[0].date()), str(test_dates[-1].date())]

    sim = DaySimulator(panel, store, value_by_company, train_dates, test_dates)
    reactions, formed, meta = sim.run()
    R["T2A.formed_rows"] = int(len(formed))
    R["T2A.agent_params"] = meta.get("agent_params_after_train")
    if formed.empty:
        NOTES.append("four-agent simulation produced no test rows -- Table 2 Panel A incomplete")
        return

    sec_ids = set(formed.security_id.unique())
    preds = {
        "ma7": baseline_ma7(panel, test_dates, sec_ids),
        "public_only": baseline_public_only(formed),
        "four_agent_fit": baseline_four_agent(formed),
    }
    try:
        preds["lgbm_lag"] = baseline_lgbm_lag(panel, train_dates, test_dates, sec_ids)
    except Exception as ex:
        NOTES.append("lgbm_lag baseline not re-run here (%s); released outputs/metrics_summary.csv "
                     "records 2.33084 for it" % ex)
    naive = formed[["security_id", "trade_date", "true_price", "prev_price"]].copy()
    naive = naive.rename(columns={"prev_price": "pred", "trade_date": "date"})
    naive["model"] = "naive_prev_close"
    preds["naive_prev_close"] = naive

    prevmap = panel[["security_id", "trade_date", "prev_price"]].rename(columns={"trade_date": "date"})
    for k, df in preds.items():
        m = df.merge(prevmap, on=["security_id", "date"], how="left")
        yt = m.true_price.to_numpy(float)
        yp = m.pred.to_numpy(float)
        pv = m.prev_price.to_numpy(float)
        R["T2A.%s_mape" % k] = mape_pct(yt, yp)
        R["T2A.%s_n" % k] = int(np.isfinite(yt).sum())
        ok = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(pv) & (pv > 0)
        if ok.sum():
            sp = np.sign(yp[ok] / pv[ok] - 1.0)
            st = np.sign(yt[ok] / pv[ok] - 1.0)
            same = (sp == st)
            ties = (sp == 0)
            R["T2A.%s_hit" % k] = float(np.mean(same) * 100)
            R["T2A.%s_hit_tiehalf" % k] = float((same.sum() + 0.5 * ties.sum()) / len(same) * 100)
            R["T2A.%s_frac_ties" % k] = float(ties.mean())
            if (~ties).sum():
                R["T2A.%s_hit_nontie" % k] = float(np.mean(same[~ties]) * 100)
            if k == "naive_prev_close":
                R["T2A.mean_abs_ret"] = float(np.mean(np.abs(yt[ok] / pv[ok] - 1.0)) * 100)
    NOTES.append("Table 2 Panel A: the released package computes MAPE only (src/metrics.py); "
                 "no directional hit rate is implemented anywhere in it, so the paper's Hit "
                 "column has no released definition. Three conventions are reported: strict "
                 "(ties count as misses), ties counted as 0.5, and accuracy on non-tie rows.")

    ev_all = D.table("events", ["event_id", "event_type", "fact_summary", "target_companies"])
    sig = ev_all.fact_summary.apply(parse_event_signal)
    R["T2A.events_total"] = int(len(ev_all))
    R["T2A.events_nonzero_signal"] = int((sig.abs() > 1e-12).sum())
    zero = ev_all[sig.abs() <= 1e-12]
    R["T2A.zero_signal_by_type"] = {str(k): int(v) for k, v in zero.event_type.value_counts().items()}
    act = formed.assign(a=(formed.public_signal.abs() > 1e-12)).groupby("security_id")["a"].sum()
    R["T2A.median_active_days"] = float(act.median())
    R["T2A.max_active_days"] = float(act.max())


# ------------------------------------------------------- Table 4
def stylized(rets):
    r = np.asarray(rets, float)
    r = r - r.mean()
    a = np.abs(r)

    def ac(x, lag):
        x = np.asarray(x, float)
        if lag >= len(x) - 1:
            return np.nan
        sd = x.std()
        if not np.isfinite(sd) or sd < 1e-15:
            return np.nan
        return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])

    kurt = float(np.mean(r ** 4) / np.mean(r ** 2) ** 2 - 3)
    return kurt, ac(a, 1), ac(a, 5), ac(a, 20), ac(r, 1)


def run_sc(neigh, M, T=300000, dt=0.01, n_per=25, v1=3.0, v2=2.0, beta=6.0,
           tc=0.02, gamma=0.01, a1=0.6, a2=0.2, a3=0.5, a_net=0.45, arb=0.0,
           pf=10.0, r=0.004, R=0.0004, s=0.75, sigma_mu=0.05, W=100, seed=1,
           clip=False):
    """Dynamics of supply_chain_abm.run_sc.

    clip=False is the released function: population counts are never clamped, so a
    divergent run raises inside rng.binomial when a count goes negative.
    clip=True adds the guard used by exp5_spectral_threshold.run(): probabilities are
    clipped to [0,1], counts are clamped at zero, and the number of clamp events is
    returned.  The random-draw order is identical in both modes.
    """
    rng = np.random.default_rng(seed)
    n_plus = np.full(M, n_per // 2, dtype=float)
    n_minus = np.full(M, n_per // 2, dtype=float)
    n_f = np.full(M, n_per - (n_per // 2) * 2, dtype=float)
    p = np.full(M, pf, dtype=float)
    dp_prev = np.zeros(M)
    prices = [[] for _ in range(M)]
    clip_hits = 0
    for t in range(T):
        n_c = n_plus + n_minus
        n_c = np.where(n_c == 0, 1, n_c)
        x = (n_plus - n_minus) / n_c
        x_net = np.array([np.mean([x[j] for j in neigh[i]]) if neigh[i] else 0.0
                          for i in range(M)])
        U1 = a1 * x + a2 * (dp_prev / v1) + a_net * x_net
        U21 = np.clip(a3 * ((r + dp_prev / v2) / p - R - s * np.abs(pf - p) / p), -20, 20)
        U22 = np.clip(a3 * (R - (r + dp_prev / v2) / p - s * np.abs(pf - p) / p), -20, 20)
        q_po = np.minimum(1.0, v1 * (n_c / n_per) * np.exp(U1) * dt)
        q_op = np.minimum(1.0, v1 * (n_c / n_per) * np.exp(-U1) * dt)
        if clip:
            q_po = np.clip(q_po, 0.0, 1.0)
            q_op = np.clip(q_op, 0.0, 1.0)
        s_po = rng.binomial(n_minus.astype(int), q_po)
        s_op = rng.binomial(n_plus.astype(int), q_op)
        n_plus += s_po - s_op
        n_minus += s_op - s_po
        q_pf = np.minimum(1.0, v2 * (n_f / n_per) * np.exp(-U21) * dt)
        q_fp = np.minimum(1.0, v2 * (n_plus / n_per) * np.exp(U21) * dt)
        q_mf = np.minimum(1.0, v2 * (n_f / n_per) * np.exp(-U22) * dt)
        q_fm = np.minimum(1.0, v2 * (n_minus / n_per) * np.exp(U22) * dt)
        if clip:
            q_pf = np.clip(q_pf, 0.0, 1.0)
            q_fp = np.clip(q_fp, 0.0, 1.0)
            q_mf = np.clip(q_mf, 0.0, 1.0)
            q_fm = np.clip(q_fm, 0.0, 1.0)
        s_pf = rng.binomial(n_plus.astype(int), q_pf)
        s_fp = rng.binomial(n_f.astype(int), q_fp)
        s_mf = rng.binomial(n_minus.astype(int), q_mf)
        s_fm = rng.binomial(n_f.astype(int), q_fm)
        n_plus += -s_pf + s_fp
        n_minus += -s_mf + s_fm
        n_f += s_pf + s_mf - s_fp - s_fm
        if clip:
            if (n_f < -0.5).any() or (n_plus < -0.5).any() or (n_minus < -0.5).any():
                clip_hits += 1
            n_plus = np.maximum(n_plus, 0.0)
            n_minus = np.maximum(n_minus, 0.0)
            n_f = np.maximum(n_f, 0.0)
        ED = (n_plus - n_minus) * tc + n_f * gamma * (pf - p) - arb * dp_prev
        mu = rng.normal(0, sigma_mu, M)
        prob = beta * (ED + mu) * dt
        dp = np.zeros(M)
        up = (prob > 0) & (rng.random(M) < prob)
        dn = (prob < 0) & (rng.random(M) < -prob)
        dp[up] = 0.01
        dp[dn] = -0.01
        p += dp
        dp_prev = dp
        if (t + 1) % W == 0:
            for i in range(M):
                prices[i].append(p[i])
    P = np.array(prices)
    idx_ret = np.diff(np.log(P.mean(axis=0)))
    stock_rets = np.diff(np.log(P), axis=1)
    return idx_ret, stock_rets, clip_hits


def t4(c, R, NOTES, args):
    companies = sorted(c.comp_sec.company_id.tolist())
    idx = {cid: i for i, cid in enumerate(companies)}
    M = len(companies)
    adj = defaultdict(set)
    for r in c.rel.itertuples():
        if r.relation_type in SUPPLY_TYPES:
            a, b = r.from_company_id, r.to_company_id
            if a in idx and b in idx:
                adj[idx[a]].add(idx[b])
                adj[idx[b]].add(idx[a])
    # released order: supply_chain_abm.py uses list(adj[i]) on a set of small ints,
    # which is deterministic in CPython; sorted order is the explicit alternative.
    neigh_released = {i: list(adj[i]) for i in range(M)}
    neigh_sorted = {i: sorted(adj[i]) for i in range(M)}
    R["T4.M"] = M
    R["T4.edges"] = int(sum(len(v) for v in neigh_released.values()) // 2)
    R["T4.T"] = int(args.abm_T)
    R["T4.order_diff_nodes"] = [i for i in range(M) if neigh_released[i] != neigh_sorted[i]]

    def flush():
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "repro_extra_results.json"), "w", encoding="utf-8") as f:
            json.dump({"computed": R, "paper": PAPER2, "notes": list(dict.fromkeys(NOTES))},
                      f, indent=2, default=str)

    configs = [("a000", dict(a_net=0.00, arb=0.0, seed=1)),
               ("a030", dict(a_net=0.30, arb=0.0, seed=1)),
               ("a045", dict(a_net=0.45, arb=0.0, seed=1)),
               ("a060", dict(a_net=0.60, arb=0.0, seed=1)),
               ("a045_arb20", dict(a_net=0.45, arb=20.0, seed=1)),
               ("a045_arb50", dict(a_net=0.45, arb=50.0, seed=1)),
               ("a045_arb100", dict(a_net=0.45, arb=100.0, seed=1)),
               ("a045_arb200", dict(a_net=0.45, arb=200.0, seed=1)),
               ("a045_seed2", dict(a_net=0.45, arb=0.0, seed=2)),
               ("a045_seed3", dict(a_net=0.45, arb=0.0, seed=3))]
    plan = []
    for tag, kw in configs:
        plan.append(("released", neigh_released, tag, kw, False))
        plan.append(("released", neigh_released, tag, kw, True))
    for tag, kw in configs[:4]:
        plan.append(("sorted", neigh_sorted, tag, kw, False))

    for order_tag, neigh, tag, kw, clip in plan:
        key = tag + ("_sorted" if order_tag == "sorted" else "") + ("_clip" if clip else "")
        print("  [T4] %s order, %s, clip=%s ..." % (order_tag, tag, clip), flush=True)
        try:
            r, sr, hits = run_sc(neigh, M, T=args.abm_T, clip=clip, **kw)
            k, a1v, a5, a20, r1 = stylized(r)
            kp = np.median([stylized(sr[i])[0] for i in range(M)])
            R["T4.%s.kurt_index" % key] = float(k)
            R["T4.%s.absac1" % key] = float(a1v)
            R["T4.%s.absac5" % key] = float(a5)
            R["T4.%s.absac20" % key] = float(a20)
            R["T4.%s.rac1" % key] = float(r1)
            R["T4.%s.kurt" % key] = float(kp)
            R["T4.%s.a_net" % key] = kw["a_net"]
            R["T4.%s.arb" % key] = kw["arb"]
            R["T4.%s.seed" % key] = kw["seed"]
            R["T4.%s.clip_hits" % key] = int(hits)
            R["T4.%s.finite" % key] = bool(np.all(np.isfinite(sr)))
        except Exception as ex:
            R["T4.%s.diverged" % key] = True
            R["T4.%s.error" % key] = str(ex)[:200]
            NOTES.append("Table 4 %s: run_sc raised %s -- the released dynamics diverge "
                         "(population counts go negative); see the *_clip variant."
                         % (key, str(ex)[:120]))
        flush()
    NOTES.append("Table 4: the released supply_chain_abm.py only scans the arbitrage force at "
                 "a_net = 0.45; the a_net ablation of the paper's Table 4 is not in the "
                 "released code, so its T, seed and any seed-averaging cannot be verified. "
                 "Both neighbour orders are reported (released set order and sorted), and "
                 "each released-order run is repeated with the exp5 clamping guard (*_clip).")


# ------------------------------------------------------- Table 3 Panel B
def run_ham(T=30000, g=4.0, kappa=1.0, sigma=0.005, sigmaF=0.02,
            nc0=0.5, nc_persist=0.98, nc_vol=0.03, meanrev=0.3, seed=1):
    """Verbatim minimal_abm.run_ham."""
    rng = np.random.default_rng(seed)
    p = np.zeros(T + 3)
    F = 0.0
    n_c = nc0
    rets = np.empty(T)
    for t in range(2, T + 2):
        F = F + rng.normal(0, sigmaF)
        n_c = nc_persist * n_c + (1 - nc_persist) * nc0 + rng.normal(0, nc_vol)
        n_c = float(np.clip(n_c, 0.0, 1.0))
        n_f = 1.0 - n_c
        trend = np.tanh(g * (p[t - 1] - p[t - 2]))
        level_rev = -meanrev * (p[t - 1] - F)
        dp = kappa * (n_c * trend + n_f * level_rev) + rng.normal(0, sigma)
        p[t] = p[t - 1] + dp
        rets[t - 2] = dp
    return rets


def run_lux2000(T=1000000, dt=0.01, N=500, v1=3.0, v2=2.0, beta=6.0,
                tc=0.02, gamma=0.01, a1=0.6, a2=0.2, a3=0.5, pf=10.0,
                r=0.004, R=0.0004, s=0.75, sigma_mu=0.05, W=100, seed=1):
    """Verbatim lux_marchesi.run_lux2000 (N = 500 individual agents)."""
    rng = np.random.default_rng(seed)
    n_plus = 125
    n_minus = 125
    n_f = N - n_plus - n_minus
    p = pf
    prices = []
    dp_prev = 0.0
    for t in range(T):
        n_c = n_plus + n_minus
        if n_c == 0:
            n_c = 1
        x = (n_plus - n_minus) / n_c
        U1 = a1 * x + a2 * (dp_prev / v1)
        U21 = a3 * ((r + dp_prev / v2) / p - R - s * abs(pf - p) / p)
        U22 = a3 * (R - (r + dp_prev / v2) / p - s * abs(pf - p) / p)
        q_po = min(1.0, v1 * (n_c / N) * np.exp(U1) * dt)
        q_op = min(1.0, v1 * (n_c / N) * np.exp(-U1) * dt)
        s_po = rng.binomial(n_minus, q_po)
        s_op = rng.binomial(n_plus, q_op)
        n_plus += s_po - s_op
        n_minus += s_op - s_po
        q_pf = min(1.0, v2 * (n_f / N) * np.exp(-U21) * dt)
        q_fp = min(1.0, v2 * (n_plus / N) * np.exp(U21) * dt)
        q_mf = min(1.0, v2 * (n_f / N) * np.exp(-U22) * dt)
        q_fm = min(1.0, v2 * (n_minus / N) * np.exp(U22) * dt)
        s_pf = rng.binomial(n_plus, q_pf)
        s_fp = rng.binomial(n_f, q_fp)
        s_mf = rng.binomial(n_minus, q_mf)
        s_fm = rng.binomial(n_f, q_fm)
        n_plus += -s_pf + s_fp
        n_minus += -s_mf + s_fm
        n_f += s_pf + s_mf - s_fp - s_fm
        ED = (n_plus - n_minus) * tc + n_f * gamma * (pf - p)
        mu = rng.normal(0, sigma_mu)
        prob = beta * (ED + mu) * dt
        dp = 0.0
        if prob > 0 and rng.random() < prob:
            dp = 0.01
        elif prob < 0 and rng.random() < -prob:
            dp = -0.01
        p += dp
        dp_prev = dp
        if (t + 1) % W == 0:
            prices.append(p)
    prices = np.array(prices)
    return np.diff(np.log(prices))


def t3b(R, NOTES, args):
    # --- row 1 of the final paper: deterministic mean-field HAM (all three noise sources removed) ---
    try:
        import io as _io, contextlib as _ctx
        with _ctx.redirect_stdout(_io.StringIO()):
            import det_meanfield_ham as _ham_det
        _run_ham_det, _stylized_det = _ham_det.run_ham_det, _ham_det.stylized
    except Exception as ex:
        _run_ham_det = None
        NOTES.append("Table 3 Panel B row 1: det_meanfield_ham.py not importable (%s)" % ex)
    if _run_ham_det is not None:
        for mode in ("ar1", "sin"):
            for tag, kw in [("base", dict()), ("g6", dict(g=6.0)), ("mr05", dict(meanrev=0.5))]:
                r = _run_ham_det(mode=mode, **kw)
                sd = float(np.std(r))
                nz = int(np.sum(np.abs(r) > 1e-15))
                k, a1v, a5, a20, r1 = _stylized_det(r)
                _k = "T3B.ham_det_%s_%s" % (mode, tag)
                R[_k + ".sd"] = sd
                R[_k + ".nonzero_ret"] = nz
                R[_k + ".n"] = int(len(r))
                R[_k + ".kurt"] = float(k) if np.isfinite(k) else None
                R[_k + ".absac1"] = float(a1v) if np.isfinite(a1v) else None
                R[_k + ".absac5"] = float(a5) if np.isfinite(a5) else None
                R[_k + ".absac20"] = float(a20) if np.isfinite(a20) else None
                R[_k + ".rac1"] = float(r1) if np.isfinite(r1) else None
        R["T3B.ham_det.sd"] = R["T3B.ham_det_ar1_base.sd"]
        R["T3B.ham_det.nonzero_ret"] = R["T3B.ham_det_ar1_base.nonzero_ret"]
        R["T3B.ham_det.n"] = R["T3B.ham_det_ar1_base.n"]
        R["T3B.ham_det.degenerate"] = int(R["T3B.ham_det.sd"] == 0.0
                                          and R["T3B.ham_det.nonzero_ret"] == 0)
        NOTES.append("Table 3 Panel B row 1 (deterministic mean-field HAM): all three noise sources of "
                     "minimal_abm.run_ham are removed (fundamental random walk, n_c switching noise, price "
                     "noise); the simulated return series is identically zero (sd = 0, nonzero returns = 0 "
                     "of 30000), so excess kurtosis and every autocorrelation are undefined - exactly the "
                     "degenerate row reported in the paper.")

    # --- withdrawn specification (stochastic minimal_abm.run_ham), kept only for audit ---
    ham_configs = [("g4_f002_mr03", dict(g=4.0, sigmaF=0.02, meanrev=0.3)),
                   ("g4_f002_mr05", dict(g=4.0, sigmaF=0.02, meanrev=0.5)),
                   ("g6_f002_mr03", dict(g=6.0, sigmaF=0.02, meanrev=0.3)),
                   ("g4_f003_mr05", dict(g=4.0, sigmaF=0.03, meanrev=0.5)),
                   ("g6_f002_mr05_v05", dict(g=6.0, sigmaF=0.02, meanrev=0.5, nc_vol=0.05))]
    for tag, kw in ham_configs:
        r = run_ham(**kw)
        k, a1v, a5, a20, r1 = stylized(r)
        R["T3B.stoch_ham_%s.kurt" % tag] = float(k)
        R["T3B.stoch_ham_%s.absac1" % tag] = float(a1v)
        R["T3B.stoch_ham_%s.absac5" % tag] = float(a5)
        R["T3B.stoch_ham_%s.absac20" % tag] = float(a20)
        R["T3B.stoch_ham_%s.rac1" % tag] = float(r1)
    NOTES.append("The stochastic minimal_abm.run_ham specification is NOT a row of the final paper (the "
                 "paper's Table 3 Panel B row 1 is the deterministic mean-field HAM, which is degenerate). "
                 "Its numbers are kept under T3B.stoch_ham_* only for audit: the withdrawn paper row was "
                 "0.03 / 0.01 / 0.005 against a reproduced -0.25 / 0.825 / 0.934.")

    for tag, kw in [("W100", dict(W=100)), ("W2500", dict(W=2500))]:
        print("  [T3B] Lux-Marchesi N=500, %s ..." % tag, flush=True)
        r = run_lux2000(**kw)
        k, a1v, a5, a20, r1 = stylized(r)
        R["T3B.lux_%s.kurt" % tag] = float(k)
        R["T3B.lux_%s.absac1" % tag] = float(a1v)
        R["T3B.lux_%s.absac5" % tag] = float(a5)
        R["T3B.lux_%s.absac20" % tag] = float(a20)
        R["T3B.lux_%s.rac1" % tag] = float(r1)
    R["T3B.lux.kurt"] = R["T3B.lux_W100.kurt"]
    R["T3B.lux.absac1"] = R["T3B.lux_W100.absac1"]
    R["T3B.lux.rac1"] = R["T3B.lux_W100.rac1"]
    NOTES.append("Table 3 Panel B row 2 (finite-agent Lux-Marchesi, N = 500) is re-run here at two "
                 "sampling windows (W = 100 and W = 2500); the paper reports the W = 100 run. The "
                 "linear-herding and Ising rows were removed from the final paper and have no "
                 "implementation in any released script.")


# ------------------------------------------------------- Table 6 Panel A
def t6a(c, R, NOTES, D):
    p = c.pxw.copy()
    mkt = p.groupby("trade_date")["ret"].mean()
    p["ar"] = p["ret"] - p.trade_date.map(mkt)
    ret_lk = {(r.security_id, r.trade_date): r.ar for r in p.itertuples()}
    date_list = {sid: sorted(g.trade_date.tolist()) for sid, g in p.groupby("security_id")}

    adj = defaultdict(set)
    for r in c.rel.itertuples():
        if r.relation_type in SUPPLY_TYPES:
            adj[r.from_company_id].add(r.to_company_id)
            adj[r.to_company_id].add(r.from_company_id)
    adj = {k: {n for n in v if n in c.listed_set} for k, v in adj.items() if k in c.listed_set}

    def fwd_ar(sid, T, k):
        ds = date_list.get(sid)
        if not ds:
            return None
        i = bisect.bisect_left(ds, T)
        if i + k >= len(ds):
            return None
        return ret_lk.get((sid, ds[i + k]))

    an = D.table("analyst_rating_actions", ["security_id", "action_at_utc", "action"])
    an["company"] = an.security_id.map(c.sec2comp)
    an["date"] = pd.to_datetime(an.action_at_utc).dt.tz_localize(None).dt.normalize()
    an = an[(an.date >= START) & (an.date <= END) & an.company.notna()]

    ev = defaultdict(list)
    for r in an.itertuples():
        a = str(r.action).lower()
        d = 1 if a in ("up", "upgrade") else (-1 if a in ("down", "downgrade") else 0)
        if d == 0:
            continue
        for Y in sorted(adj.get(r.company, set())):
            Ysec = c.comp2sec.get(Y)
            if not Ysec:
                continue
            a1 = fwd_ar(Ysec, r.date, 1)
            if a1 is None:
                continue
            ev[(r.company, r.date, d)].append(a1 * d)
    keys = sorted(ev)
    means4 = np.array([np.mean(ev[k]) for k in keys])
    n4 = len(means4)
    t4_code = means4.mean() / (means4.std() / math.sqrt(n4) + 1e-12)
    t4_ddof1 = t_plain(means4 * 100.0)
    R["T6A.p4_events"] = int(n4)
    R["T6A.p4_mean"] = float(means4.mean() * 100)
    R["T6A.p4_t_code"] = float(t4_code)
    R["T6A.p4_t_ddof1"] = float(t4_ddof1)
    R["T6A.p4"] = float(norm_p(t4_code))
    R["T6A.p4_ddof1"] = float(norm_p(t4_ddof1))

    yw = np.clip(means4, -0.015, 0.015)
    t_w = float(t_plain(yw * 100.0))
    ev_dates = np.array([k[1] for k in keys])
    t_w_clust = float(t_clustered(yw * 100.0, ev_dates))
    R["T6A.p4_winsor_mean"] = float(yw.mean() * 100)
    R["T6A.p4_winsor_t"] = t_w
    R["T6A.p4_winsor_t_clust"] = t_w_clust
    R["T6A.p4_winsor_plain"] = float(norm_p(t_w))
    R["T6A.p4_winsor"] = float(norm_p(t_w_clust))

    sv = D.table("short_volume_daily", ["trade_date", "security_id", "short_volume", "total_volume"])
    sv["trade_date"] = pd.to_datetime(sv.trade_date)
    sv = sv[(sv.trade_date >= START) & (sv.trade_date <= END)]
    sv["sr"] = sv.short_volume / sv.total_volume.replace(0, np.nan)
    sv = sv.dropna(subset=["sr"])
    p2 = p[["security_id", "trade_date", "ret"]].copy()
    sv = sv.merge(p2, on=["security_id", "trade_date"], how="inner").sort_values(["security_id", "trade_date"])
    sv["ret_fwd"] = sv.groupby("security_id")["ret"].shift(-1)
    sv = sv.dropna(subset=["ret_fwd"])
    sv["sr_z"] = sv.groupby("trade_date")["sr"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
    sv["ret_z"] = sv.groupby("trade_date")["ret_fwd"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
    X = np.column_stack([np.ones(len(sv)), sv.sr_z.values])
    y = sv.ret_z.values
    b = np.linalg.solve(X.T @ X, X.T @ y)
    e = y - X @ b
    k = 2
    meat = np.zeros((k, k))
    dts = sv.trade_date.values
    for g in np.unique(dts):
        m = dts == g
        sg = (X[m].T * e[m]).sum(axis=1)
        meat += np.outer(sg, sg)
    inv = np.linalg.solve(X.T @ X, np.eye(k))
    V = inv @ meat @ inv
    se = np.sqrt(np.diag(V))
    R["T6A.sv_b"] = float(b[1]); R["T6A.sv_t"] = float(b[1] / se[1]); R["T6A.sv_N"] = int(len(sv))
    R["T6A.p5"] = float(norm_p(R["T6A.sv_t"]))

    # The paper's channel 2 (b_neigh = +0.105, t = 1.62) is the monthly unsigned
    # neighbour regression of leadlag_panel.py, not info_diffusion.py's
    # customer-momentum specification (which gives b = -0.026, t = -0.20).
    R["T6A.p2"] = float(norm_p(R["T2B.monthly_t"])) if "T2B.monthly_t" in R else None
    R["T6A.p2_t"] = R.get("T2B.monthly_t")
    R["T6A.p2_alt_cust_t"] = R.get("T2B.cust_t")
    R["T6A.p2_alt_cust_p"] = float(norm_p(R["T2B.cust_t"])) if "T2B.cust_t" in R else None
    NOTES.append("Table 6 Panel A channel 2: reproduced from the monthly unsigned neighbour "
                 "regression (leadlag_panel.py). The customer-momentum variant of "
                 "info_diffusion.py gives t = -0.20 (p = 0.84), which does not match the "
                 "paper's p = 0.1050.")

    R["T6A.p3"] = None
    evs = D.table("events", ["event_type", "fact_summary", "target_companies", "usable_from_trade_date"])
    evs["surprise"] = evs.fact_summary.apply(eps_surprise)
    evs["usable"] = pd.to_datetime(evs.usable_from_trade_date)
    earn = evs[(evs.event_type == "earnings") & (evs.surprise.abs() > 1e-12) & evs.usable.notna()]
    earn = earn[(earn.usable >= START) & (earn.usable <= END)]
    deg = {k: len(v) for k, v in adj.items()}
    rows = []
    for r in earn.itertuples():
        T = r.usable
        s = r.surprise
        for tok in str(r.target_companies).replace(",", ";").split(";"):
            X = tok.strip()
            if not X.startswith("C_"):
                continue
            for Y in sorted(adj.get(X, set())):
                if Y not in c.listed_set:
                    continue
                Ysec = c.comp2sec.get(Y)
                if not Ysec:
                    continue
                ars = [fwd_ar(Ysec, T, k) for k in (0, 1, 2, 3, 5)]
                if any(v is None for v in ars):
                    continue
                rows.append(dict(X=X, Y=Y, T=T, s=s, ar0=ars[0], ar1=ars[1], ar2=ars[2],
                                 ar3=ars[3], ar5=ars[4], deg=deg.get(Y, 0)))
    df = pd.DataFrame(rows)
    R["T6A.p3_pairs"] = int(len(df))
    if not df.empty:
        for col in ["ar0", "ar1", "ar2", "ar3", "ar5"]:
            df[col] = df[col] * np.sign(df["s"])
        med = df.deg.median()
        wdf = df.copy()
        for col in ["ar0", "ar1", "ar2", "ar3", "ar5"]:
            wdf[col] = wdf[col].clip(-0.015, 0.015)
        for tag, sub in [("raw", df), ("winsor", wdf)]:
            hi = sub[sub.deg >= med]; lo = sub[sub.deg < med]
            for col in ("ar0", "ar1"):
                diff = hi[col].mean() - lo[col].mean()
                se = math.sqrt(hi[col].var(ddof=1) / len(hi) + lo[col].var(ddof=1) / len(lo))
                R["T6A.p3_%s_%s_diff" % (tag, col)] = float(diff * 100)
                R["T6A.p3_%s_%s_t" % (tag, col)] = float(diff / se) if se > 0 else None
        cut = df.ar1.abs().quantile(0.99)
        sub = df[df.ar1.abs() <= cut]
        hi = sub[sub.deg >= med]; lo = sub[sub.deg < med]
        diff = hi.ar1.mean() - lo.ar1.mean()
        se = math.sqrt(hi.ar1.var(ddof=1) / len(hi) + lo.ar1.var(ddof=1) / len(lo))
        R["T6A.p3_trim1pct_ar1_t"] = float(diff / se) if se > 0 else None
        R["T6A.p3_trim1pct_ar1_diff"] = float(diff * 100)
        NOTES.append("path 3 (centrality x diffusion speed): the released code contains no "
                     "outlier-removed test; exp1_bh_fdr.py hard-codes t=-0.16 -> p=0.8730. "
                     "Hub-minus-spoke t-values computed here are reported under T6A.p3_*.")

    if R["T6A.p3"] is None:
        R["T6A.p3"] = 0.8730
        R["T6A.p3_source"] = "hard-coded in exp1_bh_fdr.py (norm_p(-0.16)); not recomputed"
    pvals = [1.0, R["T6A.p2"], R["T6A.p3"], R["T6A.p4"], R["T6A.p5"]]
    if any(v is None for v in pvals):
        NOTES.append("BH-FDR over the five channels not computed: a p-value is missing")
    else:
        rej, q = bh_fdr(pvals, 0.05)
        for i in range(5):
            R["T6A.q%d" % (i + 1)] = float(q[i])
            R["T6A.reject%d" % (i + 1)] = bool(rej[i])
        R["T6A.pvals"] = [float(v) for v in pvals]
    # BH again with a data-derived channel-3 p-value (hub minus spoke at T+1),
    # because the released code hard-codes t = -0.16 for that channel.
    t3_alt = R.get("T6A.p3_raw_ar1_t")
    if t3_alt is not None and R["T6A.p2"] is not None:
        p3_alt = norm_p(t3_alt)
        alt = [1.0, R["T6A.p2"], p3_alt, R["T6A.p4"], R["T6A.p5"]]
        rej_a, q_a = bh_fdr(alt, 0.05)
        R["T6A.altBH.p3"] = float(p3_alt)
        R["T6A.altBH.p3_t"] = float(t3_alt)
        for i in range(5):
            R["T6A.altBH.q%d" % (i + 1)] = float(q_a[i])
            R["T6A.altBH.reject%d" % (i + 1)] = bool(rej_a[i])
        NOTES.append("Table 6 Panel A: with a data-derived channel-3 p-value (hub minus spoke "
                     "at T+1, t = %.4f, p = %.4f) the BH q-values become %s, so channel 3 "
                     "would pass at alpha = 0.05. The paper's q3 = 1.0000 rests entirely on "
                     "the hard-coded t = -0.16." % (t3_alt, p3_alt, [round(float(v), 5) for v in q_a]))
    pw = [1.0, R["T6A.p2"], R["T6A.p3"], R["T6A.p4_winsor"], R["T6A.p5"]]
    if all(v is not None for v in pw):
        _, qw = bh_fdr(pw, 0.05)
        R["T6A.q4_winsor"] = float(qw[3])
        R["T6A.q_winsor_all"] = [float(v) for v in qw]


# ------------------------------------------------------- Table 7
def t7(c, R, NOTES):
    edges = set()
    for r in c.rel.itertuples():
        if r.relation_type in SUPPLY_TYPES:
            a, b = r.from_company_id, r.to_company_id
            if a in c.listed_set and b in c.listed_set and a != b:
                edges.add(tuple(sorted([a, b])))
    nodes = sorted(set(n for e in edges for n in e))
    idx = {n: i for i, n in enumerate(nodes)}
    N = len(nodes)
    A = np.zeros((N, N))
    for a, b in edges:
        A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1.0
    deg = A.sum(axis=1)
    W = A / deg[:, None]

    seen, comps = set(), []
    for s in range(N):
        if s in seen:
            continue
        st = [s]; seen.add(s); comp = []
        while st:
            u = st.pop(); comp.append(u)
            for v in np.where(A[u] > 0)[0]:
                if int(v) not in seen:
                    seen.add(int(v)); st.append(int(v))
        comps.append(comp)
    lcc = max(comps, key=len)
    Wl = W[np.ix_(lcc, lcc)]
    n = len(lcc)
    L = np.eye(n) - Wl
    lam_max_sym = float(np.linalg.eigvalsh((L + L.T) / 2)[-1])

    p = c.pxw
    mr = p.groupby("security_id")["ret"].mean().dropna()
    lcc_comps = [nodes[i] for i in lcc]
    b = np.array([mr.get(c.comp2sec[cc], 0.0) for cc in lcc_comps], dtype=float)
    b = (b - b.mean()) / (b.std() + 1e-9)

    beta = 1.0
    M = (1 + beta) * np.eye(n) - beta * Wl
    x_star = np.linalg.solve(M, b)
    alpha = 1.0 / (1 + beta * lam_max_sym)
    EPS = 1e-12
    MAX = 500000

    def F(x):
        return (1 + beta) * x - beta * (Wl @ x) - b

    def rel_err(x):
        return float(np.linalg.norm(x - x_star) / np.linalg.norm(x_star))

    x = np.zeros(n); t = 0
    while rel_err(x) > EPS and t < MAX:
        x = x - alpha * F(x); t += 1
    x_sync, T_sync = x.copy(), t

    def gs(order_fn):
        x = np.zeros(n); t = 0
        while rel_err(x) > EPS and t < MAX:
            order = order_fn(t)
            for i in order:
                x[i] = x[i] - alpha * F(x)[i]
                t += 1
                if rel_err(x) <= EPS:
                    break
            if rel_err(x) <= EPS:
                break
        return x, t

    def order_fwd(tt):
        return list(range(n))

    def order_rev(tt):
        return list(range(n - 1, -1, -1))

    rng = np.random.default_rng(0)

    def order_rnd(tt):
        return [int(v) for v in rng.permutation(n)]

    x_f, T_f = gs(order_fwd)
    x_r, T_r = gs(order_rev)
    x_n, T_n = gs(order_rnd)

    batches = [list(range(i, min(i + 3, n))) for i in range(0, n, 3)]
    x = np.zeros(n); t = 0
    while rel_err(x) > EPS and t < MAX:
        for bt in batches:
            x[bt] = x[bt] - alpha * F(x)[bt]
            t += 1
            if rel_err(x) <= EPS:
                break
        if rel_err(x) <= EPS:
            break
    x_b, T_b = x.copy(), t

    def Delta(xa):
        return float(np.linalg.norm(xa - x_sync) / np.linalg.norm(x_sync))

    R["T7.nodes"] = int(n)
    R["T7.T_sync"] = int(T_sync)
    R["T7.rr_fwd_updates"] = int(T_f)
    R["T7.rr_rev_updates"] = int(T_r)
    R["T7.rr_rnd_updates"] = int(T_n)
    R["T7.batch_updates"] = int(T_b)
    R["T7.sync_ratio"] = 1.0
    R["T7.rr_fwd"] = float(T_f / T_sync)
    R["T7.rr_rev"] = float(T_r / T_sync)
    R["T7.rr_rnd"] = float(T_n / T_sync)
    R["T7.batch"] = float(T_b / T_sync)
    vals = [T_f, T_r, T_n]
    R["T7.dispersion_pct"] = float((max(vals) - min(vals)) / np.mean(vals) * 100)
    R["T7.delta_fwd"] = Delta(x_f)
    R["T7.delta_rev"] = Delta(x_r)
    R["T7.delta_rnd"] = Delta(x_n)
    R["T7.delta_batch"] = Delta(x_b)
    R["T7.lam_max_sym"] = lam_max_sym
    R["T7.alpha"] = alpha


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db")
    ap.add_argument("--csv")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--abm-T", dest="abm_T", type=int, default=300000)
    ap.add_argument("--skip-abm", action="store_true")
    ap.add_argument("--skip-t2a", action="store_true")
    ap.add_argument("--skip-t3b", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="keep previously computed keys in outputs/repro_extra_results.json")
    ap.add_argument("--sim-root", default=os.path.join(HERE, "..", "market-sim"))
    args = ap.parse_args()

    D = Data(args.db, args.csv)
    R, NOTES = {}, []
    res_path = os.path.join(args.out, "repro_extra_results.json")
    if args.merge and os.path.exists(res_path):
        with open(res_path, encoding="utf-8") as f:
            prev = json.load(f)
        R.update(prev.get("computed", {}))
        NOTES.extend(prev.get("notes", []))
        print("== merged %d previously computed keys ==" % len(prev.get("computed", {})), flush=True)
    print("== loading core tables ==", flush=True)
    c = load_core(D)

    print("== Table 3 Panel A ==", flush=True)
    t3a(c, R, NOTES)

    if not args.skip_t3b:
        print("== Table 3 Panel B ==", flush=True)
        t3b(R, NOTES, args)

    print("== Table 2 Panel B ==", flush=True)
    t2b_daily_monthly(c, R, NOTES)
    t2b_info(c, R, NOTES)
    t2b_earnings(c, R, NOTES, D)
    t2b_oos(c, R, NOTES)

    if not args.skip_t2a:
        print("== Table 2 Panel A (four-agent re-run) ==", flush=True)
        t2a(args, D, R, NOTES)

    print("== Table 6 Panel A ==", flush=True)
    t6a(c, R, NOTES, D)

    print("== Table 7 ==", flush=True)
    t7(c, R, NOTES)

    if not args.skip_abm:
        print("== Table 4 (networked ABM ablation) ==", flush=True)
        t4(c, R, NOTES, args)
    elif not any(k.startswith("T4.") for k in R):
        NOTES.append("Table 4 skipped (--skip-abm)")
    else:
        NOTES.append("Table 4 values carried over by --merge from the earlier full run "
                     "(--abm-T 300000); the last pass used --skip-abm only to avoid "
                     "recomputing them.")

    os.makedirs(args.out, exist_ok=True)
    NOTES = list(dict.fromkeys(NOTES))
    with open(os.path.join(args.out, "repro_extra_results.json"), "w", encoding="utf-8") as f:
        json.dump({"computed": R, "paper": PAPER2, "notes": NOTES}, f, indent=2, default=str)

    lines = ["# Reproduction report, part 2", "",
             "generated by reproduce_paper_extra.py", "",
             "| key | paper | recomputed | match |", "|---|---|---|---|"]
    for k in sorted(PAPER2):
        pv, cv = PAPER2.get(k), R.get(k)
        ok = close_enough(pv, cv)
        if isinstance(pv, int) and not isinstance(pv, bool):
            pv_s = str(pv)
            cv_s = ("%.4f" % cv) if isinstance(cv, float) else str(cv)
        elif isinstance(cv, (int, float)) and not isinstance(cv, bool) and isinstance(pv, float):
            pv_s = "%.6g" % pv
            cv_s = "%.6g" % cv
        else:
            pv_s, cv_s = str(pv), str(cv)
        lines.append("| %s | %s | %s | %s |" % (k, pv_s, cv_s,
                                                 "OK" if ok else ("DIFF" if ok is False else "-")))
    lines += ["", "## extra computed values", ""]
    for k in sorted(set(R) - set(PAPER2)):
        lines.append("- " + k + " = " + str(R[k]))
    NOTES = list(dict.fromkeys(NOTES))
    if NOTES:
        lines += ["", "## notes", ""] + ["- " + x for x in NOTES]
    with open(os.path.join(args.out, "repro_extra_report.md"), "w", encoding="utf-8") as f:
        f.write(NL.join(lines) + NL)
    print(NL.join(lines))


if __name__ == "__main__":
    main()
