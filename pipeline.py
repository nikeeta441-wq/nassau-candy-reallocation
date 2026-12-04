"""
Nassau Candy - Factory Reallocation & Shipping Optimisation
Offline pipeline: clean data -> train models -> cluster routes -> pre-compute scenarios.
Run once:  python pipeline.py      (the Streamlit app reads everything from ./artifacts)
"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, KFold, cross_val_predict
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, silhouette_score
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from scipy import stats
from geo import FACTORIES, PRODUCT_FACTORY, STATE_XY, haversine

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
ART = ROOT / "artifacts"; ART.mkdir(exist_ok=True)
SEED = 42
CAT = ["Product Name", "Factory", "Region", "Ship Mode"]
NUM = ["Distance", "Units", "Sales"]

# ----------------------------------------------------------------- 1. load + clean
def load_clean():
    raw = pd.read_csv(ROOT / "data" / "Nassau_Candy_Distributor.csv")
    log = {"raw_rows": len(raw)}
    df = raw.copy()
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d-%m-%Y")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%d-%m-%Y")
    df["Raw Lead Days"] = (df["Ship Date"] - df["Order Date"]).dt.days

    # The raw ship dates sit 2.5 / 3.5 / 4.5 years after the order dates - a date-shift
    # artefact in the source file. Each shift cluster is ~8 days wide; the position inside
    # the cluster is the real dispatch-to-door time. We remove the shift per cluster.
    r = df["Raw Lead Days"].values
    cuts = [1100, 1450]
    grp = np.digitize(r, cuts)
    base = np.array([np.percentile(r[grp == g], 0.5) for g in range(3)])
    df["Shift Cluster"] = grp
    df["Lead Days"] = (r - np.floor(base[grp])).astype(int)
    log["date_shift_bases"] = [float(b) for b in base]

    df["Factory"] = df["Product Name"].map(PRODUCT_FACTORY)
    st = df["State/Province"].map(STATE_XY)
    df["Cust Lat"] = [p[0] for p in st]; df["Cust Lon"] = [p[1] for p in st]
    f = df["Factory"].map(FACTORIES)
    df["Distance"] = haversine(f.map(lambda p: p[0]), f.map(lambda p: p[1]), df["Cust Lat"], df["Cust Lon"])

    # outliers: impossible lead times, and extreme order values (3x IQR on log-sales / units)
    keep = df["Lead Days"].between(0, 8)
    log["dropped_lead_outliers"] = int((~keep).sum())
    ls = np.log1p(df["Sales"]); q1, q3 = ls.quantile([.25, .75]); iqr = q3 - q1
    keep_s = ls.between(q1 - 3 * iqr, q3 + 3 * iqr) & (df["Units"] <= df["Units"].quantile(.999))
    log["dropped_value_outliers"] = int((keep & ~keep_s).sum())
    df = df[keep & keep_s].reset_index(drop=True)
    log["clean_rows"] = len(df)
    return df, log

# ----------------------------------------------------------------- 2. models
def build(model):
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("pre", pre), ("m", model)])

def rmse(y, p): return float(np.sqrt(mean_squared_error(y, p)))

def train_models(df):
    X, y = df[CAT + NUM], df["Lead Days"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=df["Ship Mode"])
    zoo = {
        "Linear Regression":  LinearRegression(),
        "Random Forest":      RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "Gradient Boosting":  GradientBoostingRegressor(n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED),
    }
    rows, fitted = [], {}
    kf = KFold(5, shuffle=True, random_state=SEED)
    for name, m in zoo.items():
        pipe = build(m).fit(Xtr, ytr)
        p = pipe.predict(Xte)
        cvp = cross_val_predict(build(m), X, y, cv=kf)
        rows.append(dict(Model=name, RMSE=rmse(yte, p), MAE=float(mean_absolute_error(yte, p)),
                         R2=float(r2_score(yte, p)), CV_RMSE=rmse(y, cvp), CV_R2=float(r2_score(y, cvp))))
        fitted[name] = pipe
    cmp = pd.DataFrame(rows)
    # accuracy + interpretability: take the most interpretable model whose RMSE is within 2 % of the best
    order = ["Linear Regression", "Gradient Boosting", "Random Forest"]   # simplest -> most opaque
    best = cmp["RMSE"].min()
    chosen = next(n for n in order if cmp.set_index("Model").loc[n, "RMSE"] <= best * 1.02)
    cmp["Selected"] = cmp["Model"] == chosen
    return cmp, fitted, chosen, (Xte, yte)

# ----------------------------------------------------------------- 3. clustering
def cluster_routes(df, resid):
    d = df.copy(); d["Resid"] = resid
    d["Excess"] = d["Lead Days"] - d.groupby("Ship Mode")["Lead Days"].transform("mean")   # mode-adjusted lead
    g = d.groupby(["Factory", "State/Province"]).agg(
        Orders=("Row ID", "count"), Units=("Units", "sum"), Sales=("Sales", "sum"),
        Profit=("Gross Profit", "sum"), AvgLead=("Lead Days", "mean"), ExcessLead=("Excess", "mean"),
        LeadSD=("Lead Days", "std"), Distance=("Distance", "mean"),
        StdShare=("Ship Mode", lambda s: (s == "Standard Class").mean())).reset_index()
    g["LeadSD"] = g["LeadSD"].fillna(0)
    g["Margin"] = g["Profit"] / g["Sales"]
    g = g[g["Orders"] >= 5].reset_index(drop=True)          # need a few orders to call a route
    feats = ["ExcessLead", "LeadSD", "Distance", "Orders", "Margin"]
    Z = StandardScaler().fit_transform(g[feats].assign(Orders=np.log1p(g["Orders"])))
    best_k, best_s = 3, -1
    for k in range(3, 7):
        s = silhouette_score(Z, KMeans(k, n_init=10, random_state=SEED).fit_predict(Z))
        if s > best_s: best_k, best_s = k, s
    km = KMeans(best_k, n_init=20, random_state=SEED).fit(Z)
    g["Cluster"] = km.labels_
    prof = g.groupby("Cluster")[["ExcessLead", "LeadSD", "Distance", "Orders", "Margin"]].mean()
    names = {}
    for c, r in prof.iterrows():
        if r.Orders > prof.Orders.quantile(.75): names[c] = "High-volume, slow lane" if r.ExcessLead > 0.25 else "High-volume core (on-norm)"
        elif r.ExcessLead == prof.ExcessLead.max(): names[c] = "Consistently slow"
        elif r.ExcessLead == prof.ExcessLead.min(): names[c] = "Consistently fast"
        elif r.LeadSD == prof.LeadSD.max(): names[c] = "Volatile"
        else: names[c] = "Low-volume, mixed"
    # ensure unique labels
    seen = {}
    for c in list(names):
        seen[names[c]] = seen.get(names[c], 0) + 1
        if seen[names[c]] > 1: names[c] += f" ({seen[names[c]]})"
    g["ClusterName"] = g["Cluster"].map(names)

    # route-level slowness test (is there any real geographic effect once ship mode is removed?)
    groups = [x["Excess"].values for _, x in d.groupby("State/Province") if len(x) >= 10]
    F, p = stats.f_oneway(*groups)
    fac = [x["Excess"].values for _, x in d.groupby("Factory")]
    Ff, pf = stats.f_oneway(*fac)
    rho = stats.spearmanr(d["Distance"], d["Excess"])

    # congestion: region x product combos with high demand share AND above-average mode-adjusted lead
    c = d.groupby(["Region", "Product Name"]).agg(Orders=("Row ID", "count"), Units=("Units", "sum"),
            ExcessLead=("Excess", "mean"), P90=("Lead Days", lambda s: s.quantile(.9))).reset_index()
    c["VolPct"] = c["Orders"].rank(pct=True); c["SlowPct"] = c["ExcessLead"].rank(pct=True)
    c["CongestionIndex"] = (100 * np.sqrt(c["VolPct"] * c["SlowPct"])).round(1)
    c["Flag"] = np.where((c["VolPct"] >= .6) & (c["ExcessLead"] > 0), "Congested", "OK")
    stats_out = dict(k=int(best_k), silhouette=float(best_s), state_F=float(F), state_p=float(p),
                     factory_F=float(Ff), factory_p=float(pf), dist_spearman=float(rho.statistic), dist_p=float(rho.pvalue))
    return g, c.sort_values("CongestionIndex", ascending=False), stats_out

# ----------------------------------------------------------------- 4. scenario grid
def build_scenarios(df, pipe, resid_sd_by_mode):
    """For every product, push its historical orders through the model as if shipped from each factory."""
    pieces = []
    for prod, sub in df.groupby("Product Name"):
        cur = PRODUCT_FACTORY[prod]
        base_pred = pipe.predict(sub[CAT + NUM])
        for fac in FACTORIES:
            # Identification: product and factory are perfectly collinear in the history, so a factory "intercept" is not
            # learnable. Only the distance channel is identified (see validation.py), so we change distance and leave the
            # factory feature at its observed value.
            s = sub.copy()
            fl = FACTORIES[fac]
            s["Distance"] = haversine(fl[0], fl[1], s["Cust Lat"], s["Cust Lon"])
            pred = pipe.predict(s[CAT + NUM])
            out = pd.DataFrame({
                "Product": prod, "Factory": fac, "Current Factory": cur, "Region": s["Region"].values,
                "Ship Mode": s["Ship Mode"].values, "Units": s["Units"].values, "Sales": s["Sales"].values,
                "Profit": s["Gross Profit"].values, "PredCur": base_pred, "PredAlt": pred,
                "DistCur": sub["Distance"].values, "DistAlt": s["Distance"].values})
            out["UD_cur"] = out["Units"] * out["DistCur"]; out["UD_alt"] = out["Units"] * out["DistAlt"]
            pieces.append(out)
    big = pd.concat(pieces, ignore_index=True)
    big["w_pc"] = big["PredCur"]; big["w_pa"] = big["PredAlt"]
    key = ["Product", "Factory", "Current Factory", "Region", "Ship Mode"]
    agg = big.groupby(key).agg(Orders=("Units", "size"), Units=("Units", "sum"), Sales=("Sales", "sum"),
                               Profit=("Profit", "sum"), PredCur=("PredCur", "mean"), PredAlt=("PredAlt", "mean"),
                               DistCur=("DistCur", "mean"), DistAlt=("DistAlt", "mean"),
                               UD_cur=("UD_cur", "sum"), UD_alt=("UD_alt", "sum")).reset_index()
    # how much evidence do we have for the *alternative* factory making this product? (none, unless it's the incumbent)
    agg["Incumbent"] = agg["Factory"] == agg["Current Factory"]
    return agg

# ----------------------------------------------------------------- main
def main():
    df, log = load_clean()
    cmp, fitted, chosen, (Xte, yte) = train_models(df)
    pipe = fitted[chosen]
    X = df[CAT + NUM]
    kf = KFold(5, shuffle=True, random_state=SEED)
    cvp = cross_val_predict(build({"Linear Regression": LinearRegression(),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED)}[chosen]),
        X, df["Lead Days"], cv=kf)
    resid = df["Lead Days"].values - cvp
    df["Pred"] = cvp
    sd_mode = pd.Series(resid, index=df.index).groupby(df["Ship Mode"]).std().to_dict()
    p90 = df.groupby("Ship Mode")["Lead Days"].quantile(.9).to_dict()

    # permutation importance on the held-out set (interpretability)
    pi = permutation_importance(pipe, Xte, yte, n_repeats=10, random_state=SEED, scoring="neg_root_mean_squared_error")
    imp = pd.DataFrame({"Feature": CAT + NUM, "Importance": pi.importances_mean, "SD": pi.importances_std}).sort_values("Importance", ascending=False)

    routes, congestion, cstats = cluster_routes(df, resid)
    scen = build_scenarios(df, pipe, sd_mode)

    # also keep the other two models' predictions for the same scenarios (used for model-agreement confidence)
    agree = []
    for name, m in fitted.items():
        if name == chosen: continue
        agree.append(name)
    alt_models = {n: fitted[n] for n in agree}
    for n, m in alt_models.items():
        tmp = []
        for prod, sub in df.groupby("Product Name"):
            for fac in FACTORIES:
                s = sub.copy()
                fl = FACTORIES[fac]; s["Distance"] = haversine(fl[0], fl[1], s["Cust Lat"], s["Cust Lon"])
                bp = m.predict(sub[CAT + NUM]); ap = m.predict(s[CAT + NUM])
                t = pd.DataFrame({"Product": prod, "Factory": fac, "Region": s["Region"].values,
                                  "Ship Mode": s["Ship Mode"].values, "d": ap - bp})
                tmp.append(t)
        d = pd.concat(tmp).groupby(["Product", "Factory", "Region", "Ship Mode"])["d"].mean().rename(f"Delta_{n}")
        scen = scen.merge(d.reset_index(), on=["Product", "Factory", "Region", "Ship Mode"], how="left")

    eda = dict(
        total_sales=float(df["Sales"].sum()), total_profit=float(df["Gross Profit"].sum()),
        orders=int(df["Order ID"].nunique()), rows=int(len(df)), customers=int(df["Customer ID"].nunique()),
        mean_lead=float(df["Lead Days"].mean()),
        lead_by_mode=df.groupby("Ship Mode")["Lead Days"].mean().round(2).to_dict(),
        lead_by_region=df.groupby("Region")["Lead Days"].mean().round(3).to_dict(),
        lead_by_factory=df.groupby("Factory")["Lead Days"].mean().round(3).to_dict(),
        corr_lead_distance=float(df["Lead Days"].corr(df["Distance"])),
        mode_share=df["Ship Mode"].value_counts(normalize=True).round(4).to_dict(),
    )
    meta = dict(log=log, chosen=chosen, sd_mode=sd_mode, p90_mode=p90, cluster=cstats, eda=eda,
                factories={k: list(v) for k, v in FACTORIES.items()}, current_map=PRODUCT_FACTORY)
    json.dump(meta, open(ART / "meta.json", "w"), indent=2, default=float)
    cmp.to_csv(ART / "model_comparison.csv", index=False)
    imp.to_csv(ART / "feature_importance.csv", index=False)
    routes.to_csv(ART / "route_clusters.csv", index=False)
    congestion.to_csv(ART / "congestion.csv", index=False)
    scen.to_csv(ART / "scenarios.csv", index=False)
    df.drop(columns=["Cust Lat", "Cust Lon"]).to_csv(ART / "clean_orders.csv", index=False)
    joblib.dump(pipe, ART / "model.joblib")
    print(cmp.round(4).to_string(index=False)); print("chosen:", chosen)
    print(imp.round(4).to_string(index=False)); print(json.dumps(cstats, indent=1)); print(log)

if __name__ == "__main__":
    main()
