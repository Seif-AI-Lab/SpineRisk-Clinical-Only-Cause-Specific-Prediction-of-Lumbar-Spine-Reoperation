"""Inference engine for SpineRisk (no patient-level data is needed at run time)."""
import json
import os
import numpy as np
import pandas as pd
import joblib
import shap

import config as cfg

HERE = os.path.dirname(os.path.abspath(__file__))


class SpineRiskEngine:
    def __init__(self, art_dir=None):
        d = art_dir or os.path.join(HERE, "artifacts")
        self.spec = json.load(open(os.path.join(d, "spec.json")))
        self.rsf = joblib.load(os.path.join(d, "rsf.joblib"))
        self.clf = joblib.load(os.path.join(d, "cause_clf.joblib"))
        self.background = np.load(os.path.join(d, "shap_background.npy"))
        rp = os.path.join(d, "report.json")
        self.report = json.load(open(rp)) if os.path.exists(rp) else {}
        self.enc = self.spec["encoder"]
        self.by_name = {f["name"]: f for f in cfg.FEATURES}
        self.features = [self.by_name[n] for n in self.enc["features"]]
        self.thr = self.spec["thresholds"]
        self.horizon = self.spec["horizon_days"]
        self.times = np.asarray(self.rsf.unique_times_, dtype=float)
        self._j = int(np.searchsorted(self.times, self.horizon, side="right") - 1)
        self._explainer = None

    # ------------------------------------------------------------ encoding
    def encode(self, inputs):
        """dict of raw inputs (feature name -> value) -> 1 x p array in the model's column order."""
        row = pd.DataFrame([inputs])
        X = pd.DataFrame(0.0, index=row.index, columns=self.enc["columns"])
        for f in self.features:
            n = f["name"]
            v = inputs.get(n, f["default"])
            if f["type"] == "numeric":
                X[n] = float(v) if v is not None else self.enc["medians"][n]
            elif f["type"] == "binary":
                X[n] = 1.0 if v in (1, True, "Yes") else 0.0
            else:
                v = v if v in f["options"] else f["default"]
                X[f"{n}={v}"] = 1.0
        return X.values

    # ------------------------------------------------------------ risk over time
    def risk_curve(self, x):
        """Weekly cumulative reoperation risk (0..1) from day 0 to the horizon."""
        S = self.rsf.predict_survival_function(x, return_array=True)[0]
        grid = np.arange(0, self.horizon + 1, 7.0)
        s = np.interp(grid, np.r_[0.0, self.times], np.r_[1.0, S])
        return grid, 1.0 - s

    def risk_1y(self, X):
        S = self.rsf.predict_survival_function(np.asarray(X), return_array=True)
        return 1.0 - S[:, self._j]

    # ------------------------------------------------------------ tiers and zones
    def tier(self, r):
        if r < self.thr["low_to_medium"]:
            return "Low"
        return "Medium" if r < self.thr["medium_to_high"] else "High"

    def zones(self, days, risk):
        """Days at which the curve first reaches the medium and the high threshold (None = not within 1 year)."""
        def first(th):
            idx = np.where(risk >= th)[0]
            return float(days[idx[0]]) if len(idx) else None
        return first(self.thr["low_to_medium"]), first(self.thr["medium_to_high"])

    # ------------------------------------------------------------ cause-specific probabilities
    def causes(self, x, r1y):
        """Absolute 1-year probability of each cause = P(reoperation by 1 y) x P(cause | reoperation)."""
        proba = dict(zip(self.clf.classes_, self.clf.predict_proba(x)[0]))
        rows = []
        for name in cfg.CAUSE_PRIORITY:
            n_ev = self.spec["cause_counts"].get(name, 0)
            if name in proba:
                rows.append(dict(cause=name, prob=float(r1y * proba[name]), n_events=n_ev, estimable=True))
            else:
                note = ("no reoperation reason for this exists in the registry" if not cfg.CAUSE_FLAGS.get(name)
                        else f"only {n_ev} events in training data")
                rows.append(dict(cause=name, prob=None, n_events=n_ev, estimable=False, note=note))
        if cfg.UNSPECIFIED in proba:
            rows.append(dict(cause=cfg.UNSPECIFIED, prob=float(r1y * proba[cfg.UNSPECIFIED]),
                             n_events=self.spec["cause_counts"].get(cfg.UNSPECIFIED, 0), estimable=True))
        return rows

    # ------------------------------------------------------------ SHAP
    def _f(self, X):
        return 100.0 * self.risk_1y(X)

    def shap_all(self, x, nsamples=300, inputs=None):
        """SHAP values (percentage points of 1-year risk) summed per original feature, largest first."""
        if self._explainer is None:
            self._explainer = shap.KernelExplainer(self._f, self.background)
        np.random.seed(0)
        sv = np.asarray(self._explainer.shap_values(x, nsamples=nsamples, silent=True)).reshape(-1)
        agg = {}
        for c, v in zip(self.enc["columns"], sv):
            k = c.split("=")[0]
            agg[k] = agg.get(k, 0.0) + float(v)
        out = []
        for n, v in sorted(agg.items(), key=lambda kv: -abs(kv[1])):
            f = self.by_name[n]
            val = (inputs or {}).get(n, f["default"])
            if f["type"] == "binary":
                val = "Yes" if val in (1, True, "Yes") else "No"
            out.append(dict(feature=n, label=f["label"], group=f["group"], value=val, shap=v))
        return out, float(self._explainer.expected_value)

    @staticmethod
    def top_drivers(all_shap, k=10, exclude_groups=()):
        """Top-k drivers with % contribution = |SHAP| / sum of |SHAP| over the features considered."""
        rows = [r for r in all_shap if r["group"] not in exclude_groups]
        total = sum(abs(r["shap"]) for r in rows) or 1.0
        rows = sorted(rows, key=lambda r: -abs(r["shap"]))[:k]
        return [dict(r, pct=100.0 * abs(r["shap"]) / total,
                     direction="increases" if r["shap"] > 0 else "decreases") for r in rows]
