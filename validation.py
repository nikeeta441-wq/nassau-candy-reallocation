"""
Validation of (A) the reconstructed lead-time outcome and (B) what identifies counterfactual factory effects.
Writes artifacts/validation.json. Run after pipeline.py:  python validation.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from geo import FACTORIES, PRODUCT_FACTORY, STATE_XY, haversine

ROOT = Path(__file__).parent
raw = pd.read_csv(ROOT / "data" / "Nassau_Candy_Distributor.csv")
od = pd.to_datetime(raw["Order Date"], format="%d-%m-%Y"); sd = pd.to_datetime(raw["Ship Date"], format="%d-%m-%Y")
raw["raw"] = (sd - od).dt.days; raw["oyear"] = od.dt.year
raw["cl"] = np.digitize(raw["raw"], [1100, 1450])
out = {}

# ---------------------------------------------------------------- A. reconstruction
A = {}
A["cluster_sizes"] = raw["cl"].value_counts().sort_index().to_dict()
A["cluster_ranges"] = {int(c): [int(g.min()), int(g.max())] for c, g in raw.groupby("cl")["raw"]}
A["cluster_width_days"] = {int(c): int(g.max() - g.min()) for c, g in raw.groupby("cl")["raw"]}
base_floor = np.array([np.floor(np.percentile(raw.loc[raw.cl == c, "raw"], .5)) for c in range(3)])
raw["rec"] = raw["raw"] - base_floor[raw["cl"]]

# 1. is the shift cluster informative about anything real? (it should not be)
def chi(a, b):
    t = pd.crosstab(a, b); c, p, *_ = stats.chi2_contingency(t); return dict(chi2=float(c), p=float(p))
raw["factory"] = raw["Product Name"].map(PRODUCT_FACTORY)
A["cluster_independence"] = {k: chi(raw["cl"], raw[k]) for k in ["Ship Mode", "Region", "factory", "Division"]}
A["cluster_independence"]["order_year"] = chi(raw["cl"], raw["oyear"])

# 2. does the recovered lead distribution look the same in all three clusters, within each ship mode?
rows = {}
for m, g in raw.groupby("Ship Mode"):
    tab = pd.crosstab(g["cl"], g["rec"].clip(upper=8))
    c, p, *_ = stats.chi2_contingency(tab)
    rows[m] = dict(p=float(p), mean_by_cluster=[float(x) for x in g.groupby("cl")["rec"].mean().round(3)])
A["same_dist_across_clusters"] = rows

# 3. anchor: Same Day orders should leave the same day
sdy = raw[raw["Ship Mode"] == "Same Day"]
A["same_day_zero_share"] = float((sdy["rec"] == 0).mean())
A["same_day_zero_share_by_cluster"] = {int(c): float((g["rec"] == 0).mean()) for c, g in sdy.groupby("cl")}

# 4. plausibility vs service-level definitions
A["range_by_mode"] = {m: [int(g["rec"].min()), int(g["rec"].max())] for m, g in raw.groupby("Ship Mode")}
A["mean_by_mode"] = raw.groupby("Ship Mode")["rec"].mean().round(2).to_dict()
mono = raw.groupby("Ship Mode")["rec"].mean()[["Same Day", "First Class", "Second Class", "Standard Class"]]
A["ordering_monotone"] = bool(mono.is_monotonic_increasing)

# 5. alternative reconstructions
alts = {}
sdm = [np.median(raw.loc[(raw.cl == c) & (raw["Ship Mode"] == "Same Day"), "raw"]) for c in range(3)]
alts["anchor_on_SameDay_median"] = raw["raw"] - np.array(sdm)[raw["cl"]]
alts["floor_plus_1"] = raw["raw"] - (base_floor + 1)[raw["cl"]]
alts["floor_minus_1"] = raw["raw"] - (base_floor - 1)[raw["cl"]]
alts["calendar_mod_365.25"] = (raw["raw"] % 365.25).round() - np.round(np.percentile(raw["raw"] % 365.25, .5))
res = {}
for k, v in alts.items():
    v = pd.Series(np.asarray(v), index=raw.index)
    r2 = np.corrcoef(pd.get_dummies(raw["Ship Mode"]).astype(float).values @ pd.get_dummies(raw["Ship Mode"]).astype(float).T.values[:, :1].ravel()[:0].sum() if False else v, v)[0, 1]
    # mode-only R2 (share of variance explained by ship mode)
    mm = v.groupby(raw["Ship Mode"]).transform("mean"); r2 = float(1 - ((v - mm) ** 2).sum() / ((v - v.mean()) ** 2).sum())
    res[k] = dict(exact_agree=float((v.values == raw["rec"].values).mean()), mean_abs_diff=float(np.abs(v.values - raw["rec"].values).mean()),
                  mode_R2=r2, mean=float(v.mean()))
mm = raw["rec"].groupby(raw["Ship Mode"]).transform("mean")
res["used"] = dict(exact_agree=1.0, mean_abs_diff=0.0, mode_R2=float(1 - ((raw["rec"] - mm) ** 2).sum() / ((raw["rec"] - raw["rec"].mean()) ** 2).sum()), mean=float(raw["rec"].mean()))
A["alternatives"] = res
out["A_reconstruction"] = A

# ---------------------------------------------------------------- B. identification
d = pd.read_csv(ROOT / "artifacts" / "clean_orders.csv")
d["Factory"] = d["Product Name"].map(PRODUCT_FACTORY)
B = {}
prods = sorted(d["Product Name"].unique()); facs = list(FACTORIES)
P = pd.get_dummies(d["Product Name"]).astype(float); F = pd.get_dummies(d["Factory"]).astype(float)
X = np.hstack([P.values, F.values])
B["product_dummies"] = P.shape[1]; B["factory_dummies"] = F.shape[1]
B["rank_of_product_plus_factory_dummies"] = int(np.linalg.matrix_rank(X)); B["columns"] = int(X.shape[1])
B["factory_exactly_determined_by_product"] = bool((d.groupby("Product Name")["Factory"].nunique() == 1).all())

# where does distance variation live?
dist = d["Distance"]; pm = dist.groupby(d["Product Name"]).transform("mean")
B["distance_variance_share_between_products"] = float(1 - ((dist - pm) ** 2).sum() / ((dist - dist.mean()) ** 2).sum())
B["distance_sd_within_product_miles"] = float(np.sqrt(((dist - pm) ** 2).mean()))

# within-product fixed-effects regression: lead ~ product FE + ship-mode FE + region FE + distance(1000mi)
def fe_slope(df, cluster_fe=False):
    y = df["Lead Days"].values.astype(float)
    cols = [pd.get_dummies(df["Product Name"]).astype(float), pd.get_dummies(df["Ship Mode"], drop_first=True).astype(float),
            pd.get_dummies(df["Region"], drop_first=True).astype(float)]
    if cluster_fe: cols.append(pd.get_dummies(df["Shift Cluster"], drop_first=True).astype(float))
    Z = pd.concat(cols, axis=1).values
    Z = np.hstack([Z, (df["Distance"].values / 1000.0)[:, None]])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    e = y - Z @ beta; n, k = Z.shape
    XtXi = np.linalg.pinv(Z.T @ Z)
    meat = (Z * e[:, None]).T @ (Z * e[:, None])
    V = XtXi @ meat @ XtXi * n / (n - k)                      # HC1
    b, se = beta[-1], np.sqrt(V[-1, -1])
    return float(b), float(se), float(b - 1.96 * se), float(b + 1.96 * se)
b, se, lo, hi = fe_slope(d)
B["fe_slope_days_per_1000mi"] = dict(est=b, se=se, ci95=[lo, hi], n=int(len(d)))
bc = fe_slope(d, cluster_fe=True)
B["fe_slope_with_shift_cluster_fe"] = dict(est=bc[0], ci95=[bc[2], bc[3]])
B["fe_slope_by_mode"] = {}
for m, g in d.groupby("Ship Mode"):
    if len(g) > 100:
        bb, ss, l, h = fe_slope(g); B["fe_slope_by_mode"][m] = dict(est=bb, ci95=[l, h], n=int(len(g)))
B["assumed_transit_penalty"] = 0.8
B["assumption_inside_ci"] = bool(lo <= 0.8 <= hi)
B["assumption_z_from_estimate"] = float((0.8 - b) / se)
B["min_detectable_effect_80pct_power"] = float(2.8 * se)

# falsification: distance to every OTHER factory should not matter either, if distance were a causal driver only via the assigned plant
fals = {}
for f in facs:
    fl = FACTORIES[f]; st = d["State/Province"].map(STATE_XY)
    dd = haversine(fl[0], fl[1], st.map(lambda p: p[0]), st.map(lambda p: p[1]))
    d2 = d.copy(); d2["Distance"] = dd.values
    bb, ss, l, h = fe_slope(d2); fals[f] = dict(est=bb, ci95=[l, h])
B["falsification_distance_to_each_factory"] = fals

# support / overlap of the counterfactual distances
sup = []
for p_, g in d.groupby("Product Name"):
    lo_, hi_ = g["Distance"].quantile([.01, .99])
    for f in facs:
        if f == PRODUCT_FACTORY[p_]: continue
        fl = FACTORIES[f]; st = g["State/Province"].map(STATE_XY)
        dd = haversine(fl[0], fl[1], st.map(lambda p: p[0]), st.map(lambda p: p[1]))
        sup.append(dict(product=p_, factory=f, inside=float(((dd >= lo_) & (dd <= hi_)).mean()), n=len(g)))
sup = pd.DataFrame(sup)
B["lowest_support_pairs"] = sup.sort_values("inside").head(5).round(3).to_dict("records")
B["counterfactual_distance_within_observed_range"] = dict(mean_share=float(np.average(sup["inside"], weights=sup["n"])),
                                                          min_share=float(sup["inside"].min()))
# product-level effect (could a product trait masquerade as a factory trait?)
d["Excess"] = d["Lead Days"] - d.groupby("Ship Mode")["Lead Days"].transform("mean")
F_, p_ = stats.f_oneway(*[g["Excess"].values for _, g in d.groupby("Product Name")])
B["product_effect_on_modeadjusted_lead"] = dict(F=float(F_), p=float(p_))
F2, p2 = stats.f_oneway(*[g["Excess"].values for _, g in d.groupby("Factory")])
B["factory_effect_on_modeadjusted_lead"] = dict(F=float(F2), p=float(p2))
out["B_identification"] = B

# ---------------------------------------------------------------- C. time-based hold-out
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pipeline import build, CAT, NUM, SEED
d["Order Date"] = pd.to_datetime(d["Order Date"]); d = d.sort_values("Order Date").reset_index(drop=True)
cut = int(len(d) * 0.75); cut_date = d["Order Date"].iloc[cut]
tr, te = d.iloc[:cut], d.iloc[cut:]
C = {"train_rows": int(len(tr)), "test_rows": int(len(te)), "train_period": [str(tr["Order Date"].min().date()), str(tr["Order Date"].max().date())],
     "test_period": [str(te["Order Date"].min().date()), str(te["Order Date"].max().date())],
     "train_shift_cluster_share": tr["Shift Cluster"].value_counts(normalize=True).round(3).sort_index().to_dict(),
     "test_shift_cluster_share": te["Shift Cluster"].value_counts(normalize=True).round(3).sort_index().to_dict()}
C["train_shift_cluster_share"] = {int(k): v for k, v in C["train_shift_cluster_share"].items()}
C["test_shift_cluster_share"] = {int(k): v for k, v in C["test_shift_cluster_share"].items()}
zoo = {"Linear Regression": LinearRegression(),
       "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
       "Gradient Boosting": GradientBoostingRegressor(n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED)}
rows = []
naive = te["Ship Mode"].map(tr.groupby("Ship Mode")["Lead Days"].mean())
rows.append(dict(Model="Ship-mode average (naive)", RMSE=float(np.sqrt(mean_squared_error(te["Lead Days"], naive))), MAE=float(mean_absolute_error(te["Lead Days"], naive)), R2=float(r2_score(te["Lead Days"], naive))))
for n, m in zoo.items():
    pipe = build(m).fit(tr[CAT + NUM], tr["Lead Days"]); p = pipe.predict(te[CAT + NUM])
    rows.append(dict(Model=n, RMSE=float(np.sqrt(mean_squared_error(te["Lead Days"], p))), MAE=float(mean_absolute_error(te["Lead Days"], p)), R2=float(r2_score(te["Lead Days"], p))))
C["results"] = rows
# does the distance finding survive out of time?
bt = fe_slope(te); C["fe_slope_test_period"] = dict(est=bt[0], ci95=[bt[2], bt[3]])
bt0 = fe_slope(tr); C["fe_slope_train_period"] = dict(est=bt0[0], ci95=[bt0[2], bt0[3]])
out["C_time_split"] = C
json.dump(out, open(ROOT / "artifacts" / "validation.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
