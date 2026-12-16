"""Data preparation shared by training and the app.

Registry structure (AAOS American Spine Registry, lumbar file)
--------------------------------------------------------------
* reop == 0  -> a PRIMARY surgery (primedate == its own ProcedureDate).
* reop == 1  -> a later REOPERATION case of the same PersonKey. Its `primedate` is the date of the primary
               surgery, `reoptime` = days from primary to this case, and the reop_* flags give the reason(s)
               for THIS reoperation.
So the model is built on the primary rows, and each primary row is linked to its first later reoperation.
"""
import numpy as np
import pandas as pd
import config as cfg

SAS_EPOCH = pd.Timestamp("1960-01-01")

REGISTRY_COLS = (
    ["CaseDetailKey", "PersonKey", "AccountId", "ProcedureDate", "primedate", "reop", "reoptime",
     "PersonDeathDate", "Age", "PersonSex", "racekey", "EthnicityKey", "PatientBMI", "ASA", "InstitutionType",
     "size", "region", "PayerStatus"]
    + [f.get("col") for f in cfg.FEATURES if f["type"] == "binary" and f["col"].startswith(("HNP", "Stenosis", "Spondyl", "Scoliosis", "Other", "Lamin", "Disc", "Foram", "PLF", "TLIF", "ALIF", "Instr", "Pelvic", "Corp", "Insertion", "Lumbar_", "Removal"))]
    + [f"ccgrp{i}" for i in range(1, 18)]
)


def read_registry(path):
    hdr = pd.read_csv(path, nrows=1, encoding="cp1252").columns
    reasons = [c for c in hdr if c.startswith("reop_")] + ["otherreop"]
    cols = [c for c in dict.fromkeys(REGISTRY_COLS + reasons) if c in hdr]
    df = pd.read_csv(path, usecols=cols, encoding="cp1252", low_memory=False)
    df["pdt"] = pd.to_datetime(df["ProcedureDate"], errors="coerce")
    df["prime"] = SAS_EPOCH + pd.to_timedelta(df["primedate"], unit="D")
    return df


# ------------------------------------------------------------------ outcome
def build_primary_dataset(df, person_keys=None, cutoff=None, odi=None):
    """One row per primary surgery with time-to-first-unplanned-reoperation within the horizon."""
    cutoff = pd.Timestamp(cutoff or cfg.DATA_CUTOFF)
    P = df[(df["reop"] == 0)].copy()
    if person_keys is not None:
        P = P[P["PersonKey"].isin(set(person_keys))]
    P = P[(P["pdt"].notna()) & (P["pdt"] <= cutoff)]
    reasons = [c for c in df.columns if c.startswith("reop_")] + [c for c in ["otherreop"] if c in df.columns]

    R = df[(df["reop"] == 1) & (df["PersonKey"].isin(set(P["PersonKey"])))].copy()
    if cfg.EARLY_STAGED_DAYS is not None:
        R = R[R["reoptime"] > cfg.EARLY_STAGED_DAYS]
    if cfg.STAGED_ANTERIOR_WINDOW_DAYS is not None:
        pf = P[["PersonKey", "pdt", "ALIF_LLIF_Cage_NoDecom", "Instrumentation", "ALIF_LLIF_Pos_Instru"]]
        pf = pf.rename(columns={"pdt": "prime", "ALIF_LLIF_Cage_NoDecom": "p_cage", "Instrumentation": "p_inst",
                                "ALIF_LLIF_Pos_Instru": "p_pos"})
        R = R.merge(pf.drop_duplicates(["PersonKey", "prime"]), on=["PersonKey", "prime"], how="left")
        anterior_only = (R["p_cage"] == 1) & (R["p_inst"].fillna(0) == 0) & (R["p_pos"].fillna(0) == 0)
        fusion = R[["Instrumentation", "PLF", "TLIF_PLIF", "ALIF_LLIF_Pos_Instru"]].fillna(0).sum(axis=1) > 0
        staged = anterior_only & fusion & (R["reoptime"] <= cfg.STAGED_ANTERIOR_WINDOW_DAYS)
        R = R[~staged].drop(columns=["p_cage", "p_inst", "p_pos"])
    R = R.sort_values("reoptime").groupby(["PersonKey", "prime"], as_index=False).first()
    R = R[["PersonKey", "prime", "reoptime"] + reasons].rename(columns={"prime": "pdt", "reoptime": "rt"})
    P = P.drop(columns=reasons + ["reoptime"], errors="ignore").merge(R, on=["PersonKey", "pdt"], how="left")

    potential = (cutoff - P["pdt"]).dt.days.astype(float)
    death = pd.to_datetime(P["PersonDeathDate"], format="%d%b%Y", errors="coerce")
    death_day = (death - P["pdt"]).dt.days.astype(float)
    death_day = death_day.where(death_day > 0)

    event = P["rt"].notna() & (P["rt"] <= cfg.HORIZON_DAYS + 1)
    censor = pd.concat([pd.Series(cfg.HORIZON_DAYS + 1.0, index=P.index), potential,
                        death_day.fillna(1e9)], axis=1).min(axis=1)
    time = np.where(event, P["rt"], censor)
    tb = cfg.TIME_BIN_DAYS
    P["time"] = np.minimum(np.ceil(np.maximum(time, 0.5) / tb) * tb, cfg.HORIZON_DAYS)
    P["event"] = event.astype(int)
    P["potential_followup"] = potential
    P["cause"] = assign_cause(P, event, reasons)
    P = P[potential > 0].reset_index(drop=True)
    if odi is not None:
        P["odi_preop"] = P["CaseDetailKey"].map(odi)
    return P


def assign_cause(P, event, reasons):
    cause = pd.Series(np.nan, index=P.index, dtype=object)
    for name in cfg.CAUSE_PRIORITY:
        cols = [c for c in cfg.CAUSE_FLAGS[name] if c in P.columns]
        if not cols:
            continue
        hit = P[cols].fillna(0).sum(axis=1) > 0
        cause = cause.where(cause.notna() | ~(hit & event), name)
    cause = cause.where(~(event & cause.isna()), cfg.UNSPECIFIED)
    return cause.where(event)


def read_preop_odi(path):
    """Pre-operative ODI per CaseDetailKey from a PROMs file in the registry's long format."""
    d = pd.read_csv(path, low_memory=False, encoding="cp1252")
    d = d[d["Pro"].astype(str).str.contains("Oswestry", case=False, na=False)]
    base = d["IntervalKey"].eq(41) if "IntervalKey" in d else pd.Series(False, index=d.index)
    d = d[base | d["interday"].between(-90, 0)]
    d = d.assign(_gap=d["interday"].abs()).sort_values("_gap").drop_duplicates("CaseDetailKey")
    return d.set_index("CaseDetailKey")["score"]


# ------------------------------------------------------------------ features
_RACE = {"White": "White", "Black or African American": "Black", "Asian": "Asian", "Not Reported": "Not reported"}
_PAYER = {1: "Medicare", 3: "Medicare", 2: "Medicaid/Public", 11: "Medicaid/Public", 4: "Military",
          5: "Commercial/Private", 6: "Commercial/Private", 7: "Commercial/Private", 8: "Commercial/Private",
          9: "Commercial/Private", 12: "Commercial/Private", 13: "Workers comp", 10: "Self-pay/Uninsured",
          14: "Self-pay/Uninsured", 15: "Unknown"}


def raw_features(P):
    """Registry columns -> one column per config feature (still unencoded)."""
    out = pd.DataFrame(index=P.index)
    num = lambda c: pd.to_numeric(P[c], errors="coerce")
    for f in cfg.FEATURES:
        n, col = f["name"], f["col"]
        if n == "age":
            out[n] = num("Age")
        elif n == "bmi":
            b = num("PatientBMI"); out[n] = b.where(b.between(15, 60))
        elif n == "sex":
            out[n] = P["PersonSex"].where(P["PersonSex"].isin(["Male", "Female"]))
        elif n == "race":
            out[n] = P["racekey"].map(_RACE).fillna("Other")
        elif n == "ethnicity":
            out[n] = P["EthnicityKey"].replace({"Not Reported": "Not reported"})
        elif n == "asa":
            a = P["ASA"].astype(str).str.upper().str.replace("E", "", regex=False).str.strip()
            out[n] = a.map({"1": "1", "2": "2", "3": "3", "4": ">=4", "5": ">=4", "6": ">=4"}).fillna("Not reported")
        elif n == "diabetes":
            out[n] = np.where(num("ccgrp11") == 1, "With complications",
                              np.where(num("ccgrp10") == 1, "Without complications", "No"))
        elif n == "liver_disease":
            out[n] = ((num("ccgrp9").fillna(0) + num("ccgrp15").fillna(0)) > 0).astype(int)
        elif n == "cancer":
            out[n] = ((num("ccgrp14").fillna(0) + num("ccgrp16").fillna(0)) > 0).astype(int)
        elif n == "institution_size":
            out[n] = P["size"].fillna("Unknown")
        elif n == "region":
            out[n] = P["region"].fillna("Unknown")
        elif n == "payer":
            out[n] = num("PayerStatus").map(_PAYER).fillna("Unknown")
        elif n == "odi_preop":
            out[n] = num("odi_preop") if "odi_preop" in P else np.nan
        elif f["type"] == "binary":
            out[n] = num(col).fillna(0).clip(0, 1).astype(int)
        else:
            out[n] = P[col]
    return out


def active_features(raw):
    """Features usable for this training set (ODI is dropped when no PROMs were supplied)."""
    feats = []
    for f in cfg.FEATURES:
        if f["name"] == "odi_preop" and raw["odi_preop"].notna().mean() < 0.5:
            continue
        feats.append(f)
    return feats


def fit_encoder(raw, feats):
    medians = {f["name"]: float(raw[f["name"]].median()) for f in feats if f["type"] == "numeric"}
    cols = []
    for f in feats:
        cols += [f"{f['name']}={o}" for o in f["options"]] if f["type"] == "categorical" else [f["name"]]
    return {"medians": medians, "columns": cols, "features": [f["name"] for f in feats]}


def encode(raw, enc):
    """Raw feature frame -> numeric matrix with fixed columns (no missing values)."""
    X = pd.DataFrame(0.0, index=raw.index, columns=enc["columns"])
    by_name = {f["name"]: f for f in cfg.FEATURES}
    for n in enc["features"]:
        f = by_name[n]
        if f["type"] == "numeric":
            X[n] = pd.to_numeric(raw[n], errors="coerce").fillna(enc["medians"][n]).astype(float)
        elif f["type"] == "binary":
            X[n] = pd.to_numeric(raw[n], errors="coerce").fillna(0).astype(float)
        else:
            v = raw[n].astype(str)
            v = v.where(v.isin(f["options"]), f["default"])
            for o in f["options"]:
                X[f"{n}={o}"] = (v == o).astype(float)
    return X
