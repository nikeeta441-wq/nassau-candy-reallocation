"""Nassau Candy - Reallocation Lab  (Streamlit)"""
import json
from pathlib import Path
import numpy as np, pandas as pd, plotly.graph_objects as go, plotly.express as px, streamlit as st
from engine import (score_scenarios, recommend, risk_flags, portfolio_kpis, apply_capacity_cap, MODES, DEFAULT_FREIGHT)
from geo import FACTORIES, STATE_XY

ART = Path(__file__).parent / "artifacts"
st.set_page_config(page_title="Nassau Candy | Reallocation Lab", page_icon="🍬", layout="wide")

# ------------------------------------------------------------------ look & feel
RASP, CARAMEL, MINT, COCOA, BLUEB, CREAM, SAND = "#B3203F", "#D98E2B", "#3FA796", "#4A2C22", "#3B4A8F", "#FBF6EE", "#E9DAC1"
FCOL = {"Lot's O' Nuts": CARAMEL, "Wicked Choccy's": RASP, "Sugar Shack": BLUEB, "Secret Factory": MINT, "The Other Factory": COCOA}
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}
h1,h2,h3 {{ font-family: 'Fraunces', Georgia, serif !important; color:{COCOA}; letter-spacing:-0.01em; }}
#MainMenu, footer {{ visibility:hidden; }}
.block-container {{ padding-top: 1.4rem; max-width: 1280px; }}
.hero {{ background: linear-gradient(115deg,{COCOA} 0%,#6b3a2c 55%,{RASP} 140%); border-radius:18px; padding:26px 32px; color:#fff; margin-bottom:18px; position:relative; overflow:hidden; }}
.hero:after {{ content:""; position:absolute; right:-40px; top:-40px; width:220px; height:220px; border-radius:50%;
  background: repeating-conic-gradient(from 0deg, rgba(255,255,255,.10) 0 12deg, transparent 12deg 24deg); }}
.hero h1 {{ color:#fff !important; margin:0; font-size:2.1rem; }}
.hero p {{ margin:.35rem 0 0; opacity:.85; max-width:720px; font-size:.98rem; }}
.kpi {{ background:#fff; border:1px solid {SAND}; border-radius:14px; padding:14px 18px; height:100%; box-shadow:0 1px 0 rgba(74,44,34,.05); }}
.kpi .lab {{ font-size:.72rem; letter-spacing:.09em; text-transform:uppercase; color:#8a6f63; font-weight:700; }}
.kpi .val {{ font-family:'Fraunces',serif; font-size:2rem; color:{COCOA}; line-height:1.15; }}
.kpi .sub {{ font-size:.8rem; color:#8a6f63; }}
.kpi.good .val {{ color:{MINT}; }} .kpi.warn .val {{ color:{CARAMEL}; }} .kpi.bad .val {{ color:{RASP}; }}
.rec {{ background:#fff; border:1px solid {SAND}; border-left:6px solid {RASP}; border-radius:12px; padding:14px 18px; margin-bottom:10px; }}
.rec .rk {{ font-family:'Fraunces',serif; font-size:1.5rem; color:{RASP}; float:left; margin-right:14px; line-height:1; }}
.rec b {{ color:{COCOA}; }} .rec .mv {{ color:#7a5c50; font-size:.92rem; }}
.pill {{ display:inline-block; padding:2px 10px; border-radius:99px; font-size:.75rem; font-weight:700; margin-right:6px; }}
.pill.g {{ background:#dff3ee; color:#1d6e61; }} .pill.a {{ background:#fbe9cc; color:#8a5a0c; }} .pill.r {{ background:#f8dce2; color:{RASP}; }}
.flag {{ padding:8px 12px; border-radius:8px; margin:4px 0; font-size:.9rem; }}
.flag.high {{ background:#f8dce2; border-left:4px solid {RASP}; }} .flag.med {{ background:#fbf0d8; border-left:4px solid {CARAMEL}; }}
.note {{ background:{SAND}55; border-radius:10px; padding:10px 14px; font-size:.88rem; color:#5b4339; }}
div[data-testid="stTabs"] button {{ font-weight:700; }}
</style>""", unsafe_allow_html=True)

def style(fig, h=380):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family="DM Sans", color=COCOA), legend=dict(orientation="h", y=-0.15),
                      title=dict(font=dict(family="Fraunces", size=17)))
    fig.update_xaxes(gridcolor="#e9dac166", zeroline=False); fig.update_yaxes(gridcolor="#e9dac166", zeroline=False)
    return fig

def kpi(col, label, value, sub="", tone=""):
    col.markdown(f'<div class="kpi {tone}"><div class="lab">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Warming up the ovens (first run trains the models)...")
def load():
    if not (ART / "scenarios.csv").exists():
        import pipeline; pipeline.main()
    meta = json.load(open(ART / "meta.json"))
    return dict(meta=meta, scen=pd.read_csv(ART / "scenarios.csv"), cmp=pd.read_csv(ART / "model_comparison.csv"),
                imp=pd.read_csv(ART / "feature_importance.csv"), routes=pd.read_csv(ART / "route_clusters.csv"),
                cong=pd.read_csv(ART / "congestion.csv"), orders=pd.read_csv(ART / "clean_orders.csv"))
D = load(); META, SCEN = D["meta"], D["scen"]
PRODUCTS = sorted(SCEN["Product"].unique()); REGIONS = sorted(SCEN["Region"].unique())

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### Controls")
    regions = st.multiselect("Destination region", REGIONS, default=REGIONS)
    modes = st.multiselect("Ship mode", MODES, default=MODES)
    prio = st.slider("Optimisation priority", 0, 100, 50, help="0 = protect profit above all. 100 = chase speed above all.",
                     format="%d") / 100
    st.caption(f"Speed **{int(prio*100)}%**  ·  Profit **{int((1-prio)*100)}%**")
    top_n = st.slider("Top-N recommendations", 1, 10, 5)
    with st.expander("Assumptions & guard-rails"):
        V = json.load(open(ART / "validation.json"))["B_identification"]["fe_slope_days_per_1000mi"]
        st.caption(f"Two things are NOT in the data: freight invoices, and any distance effect on lead time "
                   f"(estimated {V['est']:.3f} d per 1,000 mi, 95% CI {V['ci95'][0]:.2f} to {V['ci95'][1]:.2f}). Both are scenario inputs.")
        transit = st.slider("Transit-penalty stress test (days per 1,000 mi, Standard)", 0.0, 2.0, 0.0, 0.1,
                            help="0 = what the data supports. Anything above ~0.04 is a hypothesis to test in a pilot, not a finding.")
        fscale = st.slider("Freight-rate scale (x)", 0.5, 2.0, 1.0, 0.25, help="Multiplies the rates below; profit effects scale linearly with it.")
        fr = {m: fscale * st.number_input(f"Freight $/unit/1,000 mi - {m}", 0.0, 2.0, DEFAULT_FREIGHT[m], 0.01) for m in MODES}
        floor = st.slider("Profit floor (net %)", -10.0, 0.0, -3.0, 0.5)
        minconf = st.slider("Minimum scenario confidence", 0, 90, 40, 5)
        minmiles = st.slider("Minimum distance reduction to bother (%)", 0, 20, 5, 1, help="Filters out moves that barely change how far the product travels.")
        cap = st.slider("Max share of units at any one factory (%)", 30, 100, 45, 5,
                        help="No capacity data exists, so this ceiling stops the optimiser dumping everything on one site.") / 100
    st.markdown("---")
    st.caption(f"Model in use: **{META['chosen']}**  \nTraining rows: {META['log']['clean_rows']:,}")

if not regions or not modes: st.warning("Pick at least one region and one ship mode."); st.stop()
G = score_scenarios(SCEN, META, regions=regions, modes=modes, transit_days=transit, freight=fr, priority=prio)
_, CAND = recommend(G, top_n=0, min_conf=minconf, profit_floor=floor)
ALLBEST = apply_capacity_cap(G, CAND, cap=cap, min_conf=minconf, profit_floor=floor, min_miles_red=minmiles)
BEST = ALLBEST.head(top_n)
K = portfolio_kpis(ALLBEST, G, PRODUCTS)

st.markdown("""<div class="hero"><h1>Reallocation Lab</h1>
<p>Which factory should make which candy? Simulate every product-factory pairing, see what it does to delivery time, margin and risk - before anyone moves a single production line.</p></div>""", unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Factory Simulator", "What-If", "Recommendations", "Risk & Impact", "Data & Models"])

# ------------------------------------------------------------------ 1 overview
with tabs[0]:
    c = st.columns(4)
    kpi(c[0], "Lead-time reduction", f"{K['lead_red']:.1f}%", f"hypothetical: assumes {transit:.1f} d/1,000 mi (data says ~0)", "warn" if transit > 0 else "")
    kpi(c[1], "Unit-miles avoided", f"{K['miles_red']:.0f}%", "on moved products - the data-backed gain", "good" if K["miles_red"] > 0 else "")
    kpi(c[2], "Freight saving (assumed rates)", f"${K['profit_delta']:,.0f}", f"stable on {K['profit_stab']:.0f}% of moves; scales with rates", "warn")
    kpi(c[3], "Scenario confidence", f"{K['conf']:.0f}/100", f"coverage {K['coverage']:.0f}% of SKUs, {K['coverage_sales']:.0f}% of sales", "warn" if K["conf"] < 65 else "good")
    st.write("")
    l, r = st.columns([1.35, 1])
    with l:
        fig = go.Figure()
        dem = D["orders"].groupby("State/Province")["Units"].sum()
        dx = [STATE_XY[s][1] for s in dem.index]; dy = [STATE_XY[s][0] for s in dem.index]
        fig.add_trace(go.Scatter(x=dx, y=dy, mode="markers", name="Customer demand", text=dem.index, hovertemplate="%{text}<extra></extra>",
                      marker=dict(size=np.sqrt(dem.values) * 0.55 + 4, color=SAND, opacity=.75, line=dict(width=0))))
        for _, b in ALLBEST.iterrows():
            a_, z_ = FACTORIES[b["Current Factory"]], FACTORIES[b["Factory"]]
            fig.add_annotation(x=z_[1], y=z_[0], ax=a_[1], ay=a_[0], xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=3, arrowwidth=1.5 + b["Orders"] / 1200, arrowcolor=RASP, opacity=.6, text="")
        for n, (la, lo) in FACTORIES.items():
            fig.add_trace(go.Scatter(x=[lo], y=[la], mode="markers+text", text=[n], textposition="top center", showlegend=False,
                          marker=dict(size=17, color=FCOL[n], line=dict(width=2, color="#fff")), hovertemplate=n + "<extra></extra>"))
        fig.update_xaxes(visible=False, range=[-128, -58]); fig.update_yaxes(visible=False, range=[25, 56], scaleanchor="x", scaleratio=1.25)
        fig.update_layout(legend=dict(orientation="h", y=0, x=0))
        st.plotly_chart(style(fig.update_layout(title="Where production would move"), 420), width="stretch")
    with r:
        base = G[G["Incumbent"]].groupby("Current Factory")["Units"].sum()
        after = base.copy() * 0
        moved = ALLBEST.set_index("Product")["Factory"]
        for p, u in G[G["Incumbent"]].set_index("Product")["Units"].items():
            after[moved.get(p, G[(G.Product == p) & G.Incumbent]["Factory"].iloc[0])] += u
        ld = pd.DataFrame({"Factory": base.index, "Today": base.values, "After": after.reindex(base.index).fillna(0).values})
        after_extra = after.drop(base.index, errors="ignore")
        for f, u in after_extra.items(): ld.loc[len(ld)] = [f, 0, u]
        ld = ld.melt("Factory", var_name="Plan", value_name="Units")
        fig = px.bar(ld, x="Factory", y="Units", color="Plan", barmode="group", color_discrete_map={"Today": SAND, "After": RASP},
                     title="Unit load by factory")
        st.plotly_chart(style(fig, 420), width="stretch")
    st.markdown(f'<div class="note"><b>Read this first.</b> Delivery time in this history is driven by <b>ship mode</b> (Same Day ≈ 0 days, Standard ≈ 5). '
                f'Distance to the factory has no detectable effect (±0.04 days per 1,000 miles at most), so <b>the data cannot show that moving a product makes it arrive faster</b>. '
                f'What it does show is that the moves shorten the travelled distance. Dollar savings come from <i>assumed</i> freight rates and ignore plant-cost and set-up differences, '
                f'so read them as an order of magnitude, not a forecast. Use the sidebar to stress-test both assumptions, and treat a pilot as the real test.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ 2 simulator
with tabs[1]:
    prod = st.selectbox("Pick a product", PRODUCTS, key="sim_prod")
    cur_f = META["current_map"][prod]
    P = G[G["Product"] == prod].copy().sort_values("Score", ascending=False)
    st.caption(f"Currently made at **{cur_f}** · {int(P['Orders'].iloc[0]):,} orders in the selected regions / modes.")
    a, b = st.columns(2)
    with a:
        fig = px.bar(P.sort_values("LeadAlt"), x="LeadAlt", y="Factory", orientation="h", color="Factory", color_discrete_map=FCOL,
                     title="Predicted lead time (days) by factory", text=P.sort_values("LeadAlt")["LeadAlt"].round(2))
        fig.update_traces(textposition="outside"); fig.update_layout(showlegend=False, xaxis_range=[0, P["LeadAlt"].max() * 1.2])
        st.plotly_chart(style(fig, 340), width="stretch")
    with b:
        fig = px.scatter(P, x="LeadRedPct", y="ProfitPct", size=np.clip(P["Confidence"], 15, 100), color="Factory", color_discrete_map=FCOL,
                         hover_data={"Score": True, "Confidence": True}, title="Speed vs profit trade-off (bubble = confidence)")
        fig.add_hline(y=0, line_color=SAND); fig.add_vline(x=0, line_color=SAND)
        fig.update_xaxes(title="Lead-time reduction %"); fig.update_yaxes(title="Net profit change %")
        st.plotly_chart(style(fig, 340), width="stretch")
    T = P[["Factory", "Incumbent", "DistAlt", "LeadAlt", "LeadRedPct", "ProfitDelta", "ProfitPct", "RiskRedPP", "Confidence", "Score"]].rename(columns={
        "DistAlt": "Avg miles", "LeadAlt": "Lead (d)", "LeadRedPct": "Lead Δ %", "ProfitDelta": "Profit Δ $", "ProfitPct": "Profit Δ %",
        "RiskRedPP": "Late-risk Δ pts", "Incumbent": "Current?"})
    st.dataframe(T.style.format({"Avg miles": "{:,.0f}", "Lead (d)": "{:.2f}", "Lead Δ %": "{:+.1f}", "Profit Δ $": "{:+,.0f}",
                                 "Profit Δ %": "{:+.2f}", "Late-risk Δ pts": "{:+.1f}", "Confidence": "{:.0f}", "Score": "{:.1f}"})
                 .background_gradient(subset=["Score"], cmap="YlOrRd"), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 3 what-if
with tabs[2]:
    c1, c2 = st.columns(2)
    wprod = c1.selectbox("Product", PRODUCTS, key="wi_prod")
    wcur = META["current_map"][wprod]
    rec_row = ALLBEST[ALLBEST["Product"] == wprod]
    cands = [f for f in FACTORIES if f != wcur]
    default = cands.index(rec_row["Factory"].iloc[0]) if not rec_row.empty else 0
    walt = c2.selectbox("Move production to", cands, index=default, key="wi_alt")
    rows = []
    for rg in regions:
        gr = score_scenarios(SCEN, META, regions=[rg], modes=modes, transit_days=transit, freight=fr, priority=prio, products=[wprod])
        if gr.empty: continue
        x = gr[gr["Factory"] == walt].iloc[0]
        rows.append(dict(Region=rg, Current=x["LeadCur"], Proposed=x["LeadAlt"], Orders=x["Orders"], ProfitDelta=x["ProfitDelta"], RiskRed=x["RiskRedPP"]))
    R = pd.DataFrame(rows)
    tot = G[(G.Product == wprod) & (G.Factory == walt)].iloc[0]
    m = st.columns(4)
    kpi(m[0], "Lead time", f"{tot['LeadAlt']:.2f} d", f"was {tot['LeadCur']:.2f} d  ({tot['LeadRedPct']:+.1f}%)", "good" if tot["LeadRedPct"] > 0 else "bad")
    kpi(m[1], "Freight / profit", f"${tot['ProfitDelta']:+,.0f}", f"{tot['ProfitPct']:+.2f}% of net profit", "good" if tot["ProfitDelta"] >= 0 else "bad")
    kpi(m[2], "Late-delivery risk", f"{tot['RiskRedPP']:+.1f} pts", "positive = fewer late orders", "good" if tot["RiskRedPP"] > 0 else "warn")
    kpi(m[3], "Confidence", f"{tot['Confidence']:.0f}/100", "extrapolated: factory is new to this SKU" if not tot["Incumbent"] else "")
    st.write("")
    if not R.empty:
        fig = go.Figure()
        fig.add_bar(x=R["Region"], y=R["Current"], name=f"Today ({wcur})", marker_color=SAND)
        fig.add_bar(x=R["Region"], y=R["Proposed"], name=f"Proposed ({walt})", marker_color=FCOL[walt])
        for _, r_ in R.iterrows():
            fig.add_annotation(x=r_["Region"], y=max(r_["Current"], r_["Proposed"]) + .12, showarrow=False,
                               text=f"{(r_['Current']-r_['Proposed'])/max(r_['Current'],1e-9)*100:+.1f}%", font=dict(color=COCOA, size=12))
        fig.update_layout(barmode="group", title="Predicted lead time by destination region", yaxis_title="days")
        st.plotly_chart(style(fig, 380), width="stretch")
    # mode x region heat map of the lead-time change
    hm = SCEN[(SCEN.Product == wprod) & (SCEN.Factory == walt)].copy()
    hm["d"] = hm["PredCur"] - (hm["PredAlt"] + transit * hm["Ship Mode"].map({"Same Day": 0, "First Class": .5, "Second Class": .75, "Standard Class": 1}) * (hm["DistAlt"] - hm["DistCur"]) / 1000)
    pv = hm.pivot_table(index="Ship Mode", columns="Region", values="d").reindex([x for x in MODES if x in hm["Ship Mode"].unique()])
    fig = px.imshow(pv, text_auto=".2f", color_continuous_scale=["#f8dce2", "#ffffff", MINT], color_continuous_midpoint=0, aspect="auto",
                    title="Days saved per order (green = faster, pink = slower)")
    st.plotly_chart(style(fig, 300), width="stretch")

# ------------------------------------------------------------------ 4 recommendations
with tabs[3]:
    if BEST.empty:
        st.info("Nothing clears the guard-rails with the current settings. Try lowering the confidence bar or the profit floor in the sidebar.")
    else:
        st.subheader("Ranked reassignment suggestions")
        for i, (_, b) in enumerate(BEST.iterrows(), 1):
            tone = "g" if b["Confidence"] >= 65 else "a"
            st.markdown(f"""<div class="rec"><span class="rk">#{i}</span><b>{b['Product']}</b>
<div class="mv">{b['Current Factory']} &rarr; <b>{b['Factory']}</b> &nbsp;·&nbsp; {b['DistCur']:,.0f} &rarr; {b['DistAlt']:,.0f} avg miles</div>
<div style="margin-top:6px"><span class="pill a">Lead {b['LeadRedPct']:+.1f}% (only if distance matters)</span>
<span class="pill {'g' if b['ProfitDelta']>=0 else 'r'}">Freight ${b['ProfitDelta']:+,.0f} at assumed rates</span>
<span class="pill {tone}">Confidence {b['Confidence']:.0f}</span><span class="pill a">Score {b['Score']:.0f}</span></div></div>""", unsafe_allow_html=True)
        fig = px.bar(BEST.sort_values("LeadRedPct"), x="LeadRedPct", y="Product", color="Factory", color_discrete_map=FCOL, orientation="h",
                     title="Expected lead-time reduction (%)", text=BEST.sort_values("LeadRedPct")["LeadRedPct"].round(1))
        st.plotly_chart(style(fig, 80 + 60 * len(BEST)), width="stretch")
        out = BEST[["Product", "Current Factory", "Factory", "Orders", "LeadCur", "LeadAlt", "LeadRedPct", "ProfitDelta", "ProfitPct", "RiskRedPP", "Confidence", "Score"]]
        st.download_button("Download recommendations (CSV)", out.to_csv(index=False), "nassau_recommendations.csv", "text/csv")
    with st.expander("Every candidate that was considered"):
        st.dataframe(CAND[["Product", "Factory", "LeadRedPct", "ProfitPct", "RiskRedPP", "Confidence", "Score", "ScoreGain", "PassesGuard"]]
                     .sort_values(["Product", "Score"], ascending=[True, False]).round(2), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 5 risk
with tabs[4]:
    st.subheader("Warnings on the recommended moves")
    if ALLBEST.empty: st.write("No moves recommended, so nothing to warn about.")
    for _, b in ALLBEST.iterrows():
        fl = risk_flags(b, floor)
        with st.expander(f"{b['Product']}  ->  {b['Factory']}   ·   {len(fl)} flag(s)", expanded=any(k == 'high' for k, _ in fl)):
            for k, t in fl: st.markdown(f'<div class="flag {k}">{t}</div>', unsafe_allow_html=True)
            if not fl: st.success("No flags.")
    st.subheader("Concentration risk")
    if not ALLBEST.empty:
        inc = G[G["Incumbent"]].set_index("Product")
        tgt = {p: ALLBEST.set_index("Product")["Factory"].get(p, inc.loc[p, "Factory"]) for p in inc.index}
        load = pd.Series({p: inc.loc[p, "Units"] for p in inc.index}).groupby(pd.Series(tgt)).sum()
        share = (100 * load / load.sum()).sort_values(ascending=False)
        fig = px.bar(share.reset_index(), x="index" if "index" in share.reset_index().columns else share.index.name or "Factory", y=0,
                     title="Share of unit volume by factory after the move") if False else None
        sdf = share.rename("Share").reset_index(); sdf.columns = ["Factory", "Share"]
        fig = px.bar(sdf, x="Factory", y="Share", color="Factory", color_discrete_map=FCOL, title="Share of unit volume after the plan (%)", text=sdf["Share"].round(0))
        fig.add_hline(y=40, line_dash="dot", line_color=RASP, annotation_text="40% single-site ceiling")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig, 320), width="stretch")
        if share.iloc[0] > 40:
            st.markdown(f'<div class="flag high"><b>{share.index[0]}</b> would carry {share.iloc[0]:.0f}% of units. The data holds no capacity figures, '
                        f'so this plan is only safe if that site can really absorb the volume. Consider staging the moves.</div>', unsafe_allow_html=True)
    st.subheader("How fragile is the answer?")
    rows = []
    for t in [0.0, 0.4, 0.8, 1.2, 1.6]:
        g2 = score_scenarios(SCEN, META, regions=regions, modes=modes, transit_days=t, freight=fr, priority=prio)
        _, c2 = recommend(g2, top_n=0, min_conf=minconf, profit_floor=floor); b2 = apply_capacity_cap(g2, c2, cap=cap, min_conf=minconf, profit_floor=floor, min_miles_red=minmiles); k2 = portfolio_kpis(b2, g2, PRODUCTS)
        rows.append(dict(Transit=t, Moves=len(b2), LeadRed=k2["lead_red"], Profit=k2["profit_delta"]))
    sens = pd.DataFrame(rows)
    fig = go.Figure(); fig.add_bar(x=sens["Transit"], y=sens["LeadRed"], marker_color=CARAMEL, name="Lead-time reduction %")
    fig.add_scatter(x=sens["Transit"], y=sens["Moves"], mode="lines+markers", name="# moves", yaxis="y2", line=dict(color=RASP))
    fig.update_layout(title="Recommendation under different transit-penalty assumptions", xaxis_title="days per 1,000 mi",
                      yaxis_title="Lead-time reduction %", yaxis2=dict(overlaying="y", side="right", title="moves", rangemode="tozero"))
    st.plotly_chart(style(fig, 330), width="stretch")
    st.caption("At 0 the data is taken literally: distance never slows a parcel, so only freight cost drives a move. If the same factories win there, the recommendation does not depend on the assumption.")
    st.markdown("**Profit conclusion vs. freight rates** (the dollar figure is only as good as the rate)")
    rows = []
    for fm in [0.5, 1.0, 1.5, 2.0]:
        g3 = score_scenarios(SCEN, META, regions=regions, modes=modes, transit_days=transit, freight={m: v * fm / fscale for m, v in fr.items()}, priority=prio)
        _, c3 = recommend(g3, top_n=0, min_conf=minconf, profit_floor=floor); b3 = apply_capacity_cap(g3, c3, cap=cap, min_conf=minconf, profit_floor=floor, min_miles_red=minmiles)
        rows.append({"Rate vs baseline": f"{fm:.1f}x", "Moves": len(b3), "Freight saving $": round(portfolio_kpis(b3, g3, PRODUCTS)["profit_delta"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    hi = CAND[(~CAND["PassesGuard"])].sort_values("ProfitPct").head(8)
    if not hi.empty:
        st.subheader("Rejected by the guard-rails")
        st.dataframe(hi[["Product", "Factory", "LeadRedPct", "ProfitPct", "Confidence"]].round(2), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 6 data & models
with tabs[5]:
    log = META["log"]; VAL = json.load(open(ART / "validation.json"))
    st.markdown(f'<div class="note"><b>Data quality note.</b> Raw ship dates sit 2.5, 3.5 or 4.5 years after the order date (≈{int(log["date_shift_bases"][0])}, '
                f'{int(log["date_shift_bases"][1])} and {int(log["date_shift_bases"][2])} days) - a date-shift artefact in the file. Each cluster is only ~8 days wide, so we subtract the '
                f'cluster offset to recover true dispatch-to-door time (0-7 days). {log["dropped_lead_outliers"]} orders outside 0-8 days and {log["dropped_value_outliers"]} extreme-value order were removed.</div>', unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2)
    with a:
        st.markdown("**Model comparison** (20% hold-out, 5-fold CV)")
        st.dataframe(D["cmp"].style.format({c: "{:.3f}" for c in ["RMSE", "MAE", "R2", "CV_RMSE", "CV_R2"]}), hide_index=True, width="stretch")
        st.caption(f"Selected: **{META['chosen']}** - the simplest model within 2% of the best RMSE.")
        TS = VAL["C_time_split"]
        st.markdown(f"**Time-based hold-out** (train {TS['train_period'][0]} to {TS['train_period'][1]}, test {TS['test_period'][0]} to {TS['test_period'][1]})")
        st.dataframe(pd.DataFrame(TS["results"]).style.format({"RMSE": "{:.3f}", "MAE": "{:.3f}", "R2": "{:.3f}"}), hide_index=True, width="stretch")
        st.caption("No model beats a plain ship-mode average out of time: the models add nothing beyond ship mode.")
    with b:
        imp = D["imp"].sort_values("Importance")
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h", title="Permutation importance (RMSE increase, days)", color_discrete_sequence=[CARAMEL])
        st.plotly_chart(style(fig, 300), width="stretch")
    o = D["orders"]
    st.markdown("#### Sales profile")
    pr = o.groupby("Product Name").agg(Sales=("Sales", "sum"), Profit=("Gross Profit", "sum")).sort_values("Sales", ascending=False).head(8).reset_index()
    pr["Product Name"] = pr["Product Name"].str.replace("Wonka Bar - ", "").str.replace("Wonka Bar -", "")
    e1, e2 = st.columns(2)
    with e1:
        fig = px.bar(pr.melt("Product Name", var_name="Measure", value_name="US$"), y="Product Name", x="US$", color="Measure", barmode="group", orientation="h",
                     color_discrete_map={"Sales": SAND, "Profit": RASP}, title="Sales and gross profit, top 8 products")
        st.plotly_chart(style(fig.update_yaxes(autorange="reversed"), 360), width="stretch")
    with e2:
        o2 = o.assign(Month=pd.to_datetime(o["Order Date"]).dt.to_period("M").dt.to_timestamp())
        mo = o2.groupby("Month")["Sales"].sum().reset_index()
        fig = px.area(mo, x="Month", y="Sales", title="Monthly sales", color_discrete_sequence=[RASP])
        st.plotly_chart(style(fig, 360), width="stretch")
    rg = o.groupby("Region").agg(Sales=("Sales", "sum"), Profit=("Gross Profit", "sum")).reset_index()
    rg["Margin %"] = (100 * rg["Profit"] / rg["Sales"]).round(1)
    st.dataframe(rg.sort_values("Sales", ascending=False).style.format({"Sales": "{:,.0f}", "Profit": "{:,.0f}"}), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(o, x="Ship Mode", y="Lead Days", color="Ship Mode", category_orders={"Ship Mode": MODES},
                     color_discrete_sequence=[MINT, BLUEB, CARAMEL, RASP], title="Lead time by ship mode")
        st.plotly_chart(style(fig.update_layout(showlegend=False), 340), width="stretch")
    with c2:
        samp = o.sample(2500, random_state=1)
        fig = px.scatter(samp, x="Distance", y="Lead Days", color="Ship Mode", opacity=.35, title="Lead time vs distance: no slope",
                         color_discrete_sequence=[MINT, BLUEB, CARAMEL, RASP])
        st.plotly_chart(style(fig, 340), width="stretch")
    st.markdown("**Route clusters** (factory × destination state, mode-adjusted lead time)")
    rc = D["routes"]
    fig = px.scatter(rc, x="Distance", y="ExcessLead", size="Orders", color="ClusterName", hover_data=["Factory", "State/Province"],
                     title="Route clusters: distance vs lead time relative to ship-mode norm", color_discrete_sequence=[RASP, MINT, BLUEB, CARAMEL, COCOA, "#999"])
    fig.add_hline(y=0, line_color=SAND); fig.update_yaxes(title="Excess lead (days vs mode average)")
    st.plotly_chart(style(fig, 400), width="stretch")
    cg = D["cong"]
    pv = cg.pivot_table(index="Product Name", columns="Region", values="CongestionIndex")
    fig = px.imshow(pv.loc[cg.groupby("Product Name")["Orders"].sum().sort_values(ascending=False).index[:8]], text_auto=".0f",
                    color_continuous_scale=["#fff", CARAMEL, RASP], aspect="auto", title="Congestion index: region × product (top-8 SKUs by volume)")
    st.plotly_chart(style(fig, 360), width="stretch")
    VAL = json.load(open(ART / "validation.json")); VA, VB = VAL["A_reconstruction"], VAL["B_identification"]
    st.markdown("#### Validation")
    v1, v2 = st.columns(2)
    with v1:
        st.markdown("**Is the rebuilt lead time trustworthy?**")
        st.markdown(f"- Same Day orders recovered at 0 days: **{100*VA['same_day_zero_share']:.0f}%**\n"
                    f"- Mean by mode rises in the right order: **{VA['ordering_monotone']}** ({', '.join(f'{k} {v}' for k, v in VA['mean_by_mode'].items())})\n"
                    f"- Shift clusters differ by up to ~0.2 day within a mode, so a small cluster-level error cannot be ruled out\n"
                    f"- Distance result is unchanged with shift-cluster fixed effects ({VB['fe_slope_with_shift_cluster_fe']['est']:.3f} d per 1,000 mi)")
    with v2:
        st.markdown("**What identifies a factory effect?**")
        fe = VB["fe_slope_days_per_1000mi"]
        st.markdown(f"- Product and factory are perfectly collinear: rank **{VB['rank_of_product_plus_factory_dummies']}** for **{VB['columns']}** dummies\n"
                    f"- Only customer-to-factory distance varies within a product (SD {VB['distance_sd_within_product_miles']:.0f} mi)\n"
                    f"- Within-product estimate: **{fe['est']:.3f}** d per 1,000 mi, 95% CI [{fe['ci95'][0]:.3f}, {fe['ci95'][1]:.3f}]\n"
                    f"- The 0.8 planning value is far outside that interval, so it is a hypothesis, not a finding")
    cs = META["cluster"]
    st.caption(f"Does geography matter? Factory effect on mode-adjusted lead: p = {cs['factory_p']:.2f} (not significant). State effect: F = {cs['state_F']:.1f}, p = {cs['state_p']:.1e} - "
               f"real but tiny, and unrelated to distance (Spearman ρ = {cs['dist_spearman']:.3f}), so it cannot be fixed by moving production.")
