"""Train SpineRisk: Random Survival Forest (time-to-reoperation) + cause classifier + SHAP background.

Usage
-----
python train_model.py --registry LumbarQ12026v2_1.csv --cohort PROM_ODI_Cohort.csv [--proms LumbarPROMs.csv]

--registry  full registry lumbar file (every case; reop==0 primary, reop==1 reoperation)
--cohort    optional: keep only the PersonKeys of this cohort file
--proms     optional: registry PROMs file (long format) -> adds pre-operative ODI as a feature
Nothing is tuned: one fixed set of hyper-parameters (see below).
"""
import argparse, json, os, time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc, integrated_brier_score
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.util import Surv

import config as cfg
import prep

warnings.filterwarnings("ignore")
SEED = 42
RSF_PARAMS = dict(n_estimators=300, min_samples_split=100, min_samples_leaf=50, max_features="sqrt",
                  max_samples=0.5, n_jobs=-1, random_state=SEED)       # fixed, not tuned
CLF_PARAMS = dict(n_estimators=500, min_samples_leaf=10, max_features="sqrt", n_jobs=-1, random_state=SEED)


def risk_at(rsf, X, day=cfg.HORIZON_DAYS):
    S = rsf.predict_survival_function(np.asarray(X), return_array=True)
    j = int(np.searchsorted(rsf.unique_times_, day, side="right") - 1)
    return 1.0 - S[:, j]


def km_event_rate(time, event, day=cfg.HORIZON_DAYS):
    t, s = kaplan_meier_estimator(event.astype(bool), time)
    j = np.searchsorted(t, day, side="right") - 1
    return float(1 - s[j]) if j >= 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", required=True)
    ap.add_argument("--cohort", default=None)
    ap.add_argument("--proms", default=None)
    ap.add_argument("--out", default="artifacts")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    reg = prep.read_registry(a.registry)
    keys = pd.read_csv(a.cohort, usecols=["PersonKey"])["PersonKey"] if a.cohort else None
    odi = prep.read_preop_odi(a.proms) if a.proms else None
    P = prep.build_primary_dataset(reg, keys, odi=odi)
    raw = prep.raw_features(P)
    feats = prep.active_features(raw)
    enc = prep.fit_encoder(raw, feats)
    X = prep.encode(raw, enc)
    y = Surv.from_arrays(event=P["event"].astype(bool), time=P["time"].astype(float))
    groups = P["PersonKey"].values
    print(f"primary surgeries: {len(P)} | patients: {P.PersonKey.nunique()} | events <= {cfg.HORIZON_DAYS} d: {P.event.sum()}")

    # ---------------------------------------------------------------- hold-out evaluation
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, groups=groups))
    rsf = RandomSurvivalForest(**RSF_PARAMS).fit(X.values[tr], y[tr])
    r_te = risk_at(rsf, X.values[te])
    cidx = concordance_index_censored(y[te]["event"], y[te]["time"], r_te)[0]
    # AUC for "reoperation within d days" among patients with complete follow-up to d days (or an event before d)
    from sklearn.metrics import roc_auc_score
    grid, auc = [], []
    Pte = P.iloc[te]
    for d in (90, 180, cfg.HORIZON_DAYS):
        hit = (Pte["event"].values == 1) & (Pte["time"].values <= d)
        ok = hit | (Pte["potential_followup"].values >= d)
        if hit[ok].sum() > 10 and (~hit[ok]).sum() > 10:
            grid.append(d); auc.append(roc_auc_score(hit[ok], risk_at(rsf, X.values[te][ok], d)))
    grid, auc = np.array(grid), np.array(auc)
    # baseline: how well does a null model (no features) do on the same hold-out? c-index = 0.5 by definition
    cuts = np.percentile(r_te, cfg.TIER_PERCENTILES)
    tier = np.digitize(r_te, cuts)
    tiers = {}
    for k, name in enumerate(["Low", "Medium", "High"]):
        m = tier == k
        tiers[name] = dict(n=int(m.sum()), events=int(y[te][m]["event"].sum()),
                           predicted_1y_risk=float(r_te[m].mean()),
                           observed_1y_risk_KM=km_event_rate(y[te][m]["time"], y[te][m]["event"]))
    print("hold-out c-index:", round(cidx, 3), "| AUC(t):", dict(zip(grid.tolist(), np.round(auc, 3).tolist())))
    print("tiers:", json.dumps(tiers, indent=1))

    # ---------------------------------------------------------------- final model (all data)
    rsf = RandomSurvivalForest(**RSF_PARAMS).fit(X.values, y)
    cuts_final = np.percentile(risk_at(rsf, X.values[te]), cfg.TIER_PERCENTILES)  # thresholds from held-out scale
    r_all = risk_at(rsf, X.values)
    # thresholds defined on held-out predictions of the train-only model (unbiased), applied to the final model
    thresholds = dict(percentiles=list(cfg.TIER_PERCENTILES), low_to_medium=float(cuts[0]),
                      medium_to_high=float(cuts[1]), median=float(np.median(r_te)),
                      mean_pred=float(r_te.mean()), observed_overall_KM=km_event_rate(P.time.values, P.event.values))

    # ---------------------------------------------------------------- cause classifier (given a reoperation)
    ev = P[P.event == 1].copy()
    counts = ev["cause"].value_counts().to_dict()
    estimable = [c for c in cfg.CAUSE_PRIORITY + [cfg.UNSPECIFIED] if counts.get(c, 0) >= cfg.MIN_EVENTS_PER_CAUSE]
    train_ev = ev[ev["cause"].isin(estimable)]
    Xe = X.loc[train_ev.index]
    ye = train_ev["cause"].values
    cls = sorted(estimable)                       # sklearn orders classes alphabetically
    oof = np.zeros((len(Xe), len(cls)))
    for tri, tei in GroupKFold(n_splits=5).split(Xe, ye, train_ev.PersonKey.values):
        m = RandomForestClassifier(**CLF_PARAMS).fit(Xe.values[tri], ye[tri])
        pr = m.predict_proba(Xe.values[tei])
        for j, c in enumerate(m.classes_):
            oof[tei, cls.index(c)] = pr[:, j]
    prior = np.array([(ye == c).mean() for c in cls])
    ll_model = log_loss(ye, oof, labels=cls)
    ll_prior = log_loss(ye, np.tile(prior, (len(ye), 1)), labels=cls)
    clf = RandomForestClassifier(**CLF_PARAMS).fit(Xe.values, ye)
    print("cause counts:", counts, "| estimable:", estimable)
    print(f"cause classifier 5-fold log-loss {ll_model:.3f} vs prior-only {ll_prior:.3f}")

    # ---------------------------------------------------------------- SHAP background (k-means centroids = aggregates)
    km = KMeans(n_clusters=25, n_init=3, random_state=SEED).fit(X.values)
    background = km.cluster_centers_

    # ---------------------------------------------------------------- save
    joblib.dump(rsf, f"{a.out}/rsf.joblib", compress=3)
    joblib.dump(clf, f"{a.out}/cause_clf.joblib", compress=3)
    np.save(f"{a.out}/shap_background.npy", background)
    spec = dict(encoder=enc, thresholds=thresholds, horizon_days=cfg.HORIZON_DAYS,
                cause_estimable=estimable, cause_counts={k: int(v) for k, v in counts.items()},
                classes_clf=list(clf.classes_), uses_odi="odi_preop" in enc["features"],
                time_grid=[float(t) for t in rsf.unique_times_],
                train_summary=dict(n=int(len(P)), patients=int(P.PersonKey.nunique()), events=int(P.event.sum()),
                                   cutoff=cfg.DATA_CUTOFF))
    json.dump(spec, open(f"{a.out}/spec.json", "w"), indent=1)
    report = dict(holdout_cindex=float(cidx), auc_grid_days=grid.tolist(), auc=[float(x) for x in auc],
                  tiers=tiers, thresholds=thresholds, cause_counts=spec["cause_counts"],
                  cause_logloss_model=float(ll_model), cause_logloss_prior=float(ll_prior),
                  n=spec["train_summary"], rsf_params={k: str(v) for k, v in RSF_PARAMS.items()},
                  clf_params={k: str(v) for k, v in CLF_PARAMS.items()}, seconds=round(time.time() - t0, 1))
    json.dump(report, open(f"{a.out}/report.json", "w"), indent=1)
    print("done in", report["seconds"], "s")


if __name__ == "__main__":
    main()
