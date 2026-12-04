"""Scenario scoring engine. Pure functions, no Streamlit - so it can be unit-tested or reused in a notebook."""
import numpy as np, pandas as pd
from scipy.stats import norm

MODES = ["Same Day", "First Class", "Second Class", "Standard Class"]
# share of the distance effect that applies to each service level (Same Day is air/courier - distance-insensitive here)
MODE_TRANSIT_WEIGHT = {"Same Day": 0.0, "First Class": 0.5, "Second Class": 0.75, "Standard Class": 1.0}
DEFAULT_FREIGHT = {"Same Day": 0.35, "First Class": 0.18, "Second Class": 0.12, "Standard Class": 0.08}  # $ / unit / 1,000 mi


def score_scenarios(scen, meta, *, regions=None, modes=None, transit_days=0.8,
                    freight=None, priority=0.5, products=None):
    """Return one row per (product, candidate factory) with every KPI the dashboard needs."""
    freight = freight or DEFAULT_FREIGHT
    s = scen.copy()
    if regions: s = s[s["Region"].isin(regions)]
    if modes: s = s[s["Ship Mode"].isin(modes)]
    if products: s = s[s["Product"].isin(products)]
    if s.empty: return s

    dd = (s["DistAlt"] - s["DistCur"]) / 1000.0
    tw = s["Ship Mode"].map(MODE_TRANSIT_WEIGHT)
    s["LeadCur"] = s["PredCur"].clip(lower=0)
    s["LeadAlt"] = (s["PredAlt"] + transit_days * tw * dd).clip(lower=0)

    rate = s["Ship Mode"].map(freight)
    s["FreightCur"] = rate * s["UD_cur"] / 1000.0
    s["FreightAlt"] = rate * s["UD_alt"] / 1000.0

    sd = s["Ship Mode"].map(meta["sd_mode"]).clip(lower=0.2)
    sla = s["Ship Mode"].map(meta["p90_mode"]) + 0.5
    s["RiskCur"] = norm.sf((sla - s["LeadCur"]) / sd)
    s["RiskAlt"] = norm.sf((sla - s["LeadAlt"]) / sd)

    # model agreement: do the two models we did NOT pick move the same way as the one we did?
    s["Delta"] = s["PredAlt"] - s["PredCur"]
    others = [c for c in s.columns if c.startswith("Delta_")]
    s["OtherDelta"] = s[others].mean(axis=1) if others else s["Delta"]
    s["AgreeGap"] = (s["Delta"] - s["OtherDelta"]).abs() * s["Orders"]

    for c in ["Orders", "Units", "Sales", "Profit"]: s[c] = s[c].astype(float)
    wl = lambda col: s[col] * s["Orders"]
    g = s.groupby(["Product", "Factory", "Current Factory", "Incumbent"]).apply(
        lambda x: pd.Series({
            "Orders": x["Orders"].sum(), "Units": x["Units"].sum(), "Sales": x["Sales"].sum(),
            "GrossProfit": x["Profit"].sum(),
            "LeadCur": np.average(x["LeadCur"], weights=x["Orders"]),
            "LeadAlt": np.average(x["LeadAlt"], weights=x["Orders"]),
            "RiskCur": np.average(x["RiskCur"], weights=x["Orders"]),
            "RiskAlt": np.average(x["RiskAlt"], weights=x["Orders"]),
            "DistCur": np.average(x["DistCur"], weights=x["Orders"]),
            "DistAlt": np.average(x["DistAlt"], weights=x["Orders"]),
            "FreightCur": x["FreightCur"].sum(), "FreightAlt": x["FreightAlt"].sum(),
            "UDcur": x["UD_cur"].sum(), "UDalt": x["UD_alt"].sum(),
            "AgreeGap": x["AgreeGap"].sum() / x["Orders"].sum(),
        }), include_groups=False).reset_index()

    g["NetProfitCur"] = g["GrossProfit"] - g["FreightCur"]
    g["ProfitDelta"] = g["FreightCur"] - g["FreightAlt"]            # + = saves money
    g["ProfitPct"] = 100 * g["ProfitDelta"] / g["NetProfitCur"].replace(0, np.nan)
    g["LeadRedDays"] = g["LeadCur"] - g["LeadAlt"]
    g["LeadRedPct"] = 100 * g["LeadRedDays"] / g["LeadCur"].replace(0, np.nan)
    g["RiskRedPP"] = 100 * (g["RiskCur"] - g["RiskAlt"])
    g["DistDelta"] = g["DistAlt"] - g["DistCur"]

    # scenario confidence: depth of evidence x agreement between models x "has this factory ever made it?"
    depth = np.clip(g["Orders"] / 150.0, 0, 1) ** 0.5
    agree = 1 - np.clip(g["AgreeGap"] / 0.5, 0, 1)
    support = np.where(g["Incumbent"], 1.0, 0.65)
    g["Confidence"] = (100 * (0.5 * depth + 0.5 * agree) * support).round(0)

    p = priority
    S = (np.clip(g["LeadRedPct"].fillna(0) / 10, -1, 1) + 1) / 2
    P = (np.clip(g["ProfitPct"].fillna(0) / 5, -1, 1) + 1) / 2
    R = (np.clip(g["RiskRedPP"] / 10, -1, 1) + 1) / 2
    g["Score"] = (100 * (0.8 * (p * S + (1 - p) * P) + 0.2 * R)).round(1)
    return g.fillna(0)


def recommend(g, *, top_n=3, min_conf=40, profit_floor=-3.0, min_score_gain=2.0):
    """Best non-incumbent factory per product, subject to guard-rails. Returns (ranked table, all-candidates table)."""
    cand = g[~g["Incumbent"]].copy()
    cand["PassesGuard"] = (cand["Confidence"] >= min_conf) & (cand["ProfitPct"] >= profit_floor)
    base = g[g["Incumbent"]].set_index("Product")["Score"]
    cand["ScoreGain"] = cand["Score"] - cand["Product"].map(base).fillna(50)
    cand["Rank"] = cand.groupby("Product")["Score"].rank(ascending=False, method="first").astype(int)
    ok = cand[cand["PassesGuard"] & (cand["ScoreGain"] >= min_score_gain)]
    best = ok.sort_values(["Product", "Score"], ascending=[True, False]).groupby("Product").head(1)
    best = best.sort_values("Score", ascending=False).head(top_n if top_n else None)
    return best, cand


def risk_flags(row, floor=-3.0):
    """Human-readable warnings for a single scenario row."""
    f = []
    if row["ProfitPct"] < floor: f.append(("high", f"Net profit falls {abs(row['ProfitPct']):.1f}% (floor {floor:.0f}%)"))
    elif row["ProfitPct"] < 0:   f.append(("med", f"Small margin give-up of {abs(row['ProfitPct']):.1f}%"))
    if not row["Incumbent"]:     f.append(("med", "Factory has never produced this SKU - effect is extrapolated, not observed"))
    if row["Orders"] < 60:       f.append(("med", f"Thin evidence: only {int(row['Orders'])} historical orders"))
    if row["RiskRedPP"] < -1:    f.append(("high", f"Late-delivery risk rises by {abs(row['RiskRedPP']):.1f} pts"))
    if row["AgreeGap"] > 0.25:   f.append(("med", "Models disagree on the direction of the lead-time change"))
    if row["Confidence"] < 40:   f.append(("high", f"Scenario confidence only {row['Confidence']:.0f}/100"))
    return f


def portfolio_kpis(best, g, all_products):
    """Headline KPIs for the recommendation set."""
    if best.empty:
        return dict(lead_red=0.0, profit_stab=100.0, conf=0.0, coverage=0.0, coverage_sales=0.0, profit_delta=0.0, miles_red=0.0)
    base = g[g["Incumbent"]].set_index("Product")
    ords = best["Orders"].values
    lead_cur = np.average(best["LeadCur"], weights=ords); lead_alt = np.average(best["LeadAlt"], weights=ords)
    sales_cov = base.loc[best["Product"], "Sales"].sum() / base["Sales"].sum()
    stab = 100 * (best["ProfitPct"] >= -1.0).mean()      # share of moves that keep net profit within 1 % of baseline
    return dict(lead_red=100 * (lead_cur - lead_alt) / lead_cur if lead_cur else 0,
                profit_stab=stab, conf=float(np.average(best["Confidence"], weights=ords)),
                coverage=100 * len(best) / max(len(all_products), 1), coverage_sales=100 * sales_cov,
                profit_delta=float(best["ProfitDelta"].sum()),
                miles_red=100 * (1 - best["UDalt"].sum() / best["UDcur"].sum()) if best["UDcur"].sum() else 0.0)


def apply_capacity_cap(g, cand, *, cap=0.45, min_conf=40, profit_floor=-3.0, min_score_gain=2.0, min_miles_red=5.0):
    """Greedy, capacity-aware assignment. A move must also be material (>= min_miles_red % fewer unit-miles): take the best-scoring moves first, but never let one site exceed `cap` of total units.
    The source data has no capacity figures, so a share ceiling is the honest proxy."""
    inc = g[g["Incumbent"]].set_index("Product")
    load = inc.groupby("Current Factory")["Units"].sum().to_dict()
    for f in set(cand["Factory"]): load.setdefault(f, 0.0)
    total = sum(load.values()) or 1.0
    miles_red = 100 * (1 - cand["UDalt"] / cand["UDcur"].replace(0, np.nan))
    ok = cand[(cand["Confidence"] >= min_conf) & (cand["ProfitPct"] >= profit_floor) & (cand["ScoreGain"] >= min_score_gain)
              & (miles_red.fillna(0) >= min_miles_red)]
    ok = ok.sort_values("Score", ascending=False)
    done, picked = set(), []
    for idx, r in ok.iterrows():
        if r["Product"] in done: continue
        u = inc.loc[r["Product"], "Units"]
        if (load[r["Factory"]] + u) / total <= cap:
            load[r["Factory"]] += u; load[r["Current Factory"]] -= u
            done.add(r["Product"]); picked.append(idx)
    return cand.loc[picked].sort_values("Score", ascending=False)
