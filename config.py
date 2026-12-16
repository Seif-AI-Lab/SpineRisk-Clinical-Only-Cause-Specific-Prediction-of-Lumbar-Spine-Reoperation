"""SpineRisk configuration: features, outcome definition and cause mapping.

Everything that a clinician or analyst may want to change lives in this file.
"""

# ------------------------------------------------------------------ outcome
HORIZON_DAYS = 364            # 52 weeks, used as "1 year" (time is binned weekly)
TIME_BIN_DAYS = 7             # event times are rounded up to whole weeks (keeps the model small)
EARLY_STAGED_DAYS = 2         # reoperation cases on day <= 2 after the primary surgery are treated as suspected
                              # staged / same-admission procedures and are NOT counted as events (set None to count them)
STAGED_ANTERIOR_WINDOW_DAYS = 30  # reoperation within 30 d of an anterior-only (ALIF/LLIF cage, no posterior instrumentation)
                              # primary that adds fusion/instrumentation = planned second stage -> not counted (None = count)
DATA_CUTOFF = "2026-03-31"    # last day of the registry snapshot (PROMs dictionary: date1 = 24196 = 31-Mar-2026)
MIN_EVENTS_PER_CAUSE = 20     # a cause is reported only if the training data has >= this many events

# ------------------------------------------------------------------ causes
# Registry reason flags (reop_*) -> the cause classes shown in the app.
# A reoperation can have several reasons; the FIRST matching class in CAUSE_PRIORITY is used.
CAUSE_PRIORITY = ["Infection", "Hematoma/wound", "Mechanical failure", "Neural compression", "Other"]
CAUSE_FLAGS = {
    "Infection": ["reop_Infec"],
    "Hematoma/wound": ["reop_Hemawound", "reop_Othwoundcomp"],
    # Default = broad "mechanical / construct" group. Set STRICT_MECHANICAL = True to use mechfail only.
    "Mechanical failure": ["reop_mechfail", "reop_psarthro", "reop_remvhard"],
    # The registry has NO reoperation reason for neural compression / residual stenosis.
    "Neural compression": [],
    "Other": ["reop_ASD", "reop_Delirium", "reop_DVT", "reop_AcuCardiac", "reop_ChrCardiac",
              "reop_AcuPulmonary", "reop_ChrPulmonary", "reop_GI", "reop_Renal", "reop_stroke",
              "reop_PostopPain", "reop_OthUnspecPain", "otherreop"],
}
STRICT_MECHANICAL = False
if STRICT_MECHANICAL:
    CAUSE_FLAGS["Mechanical failure"] = ["reop_mechfail"]
UNSPECIFIED = "No reason recorded"      # reoperation with every reason flag = 0

# ------------------------------------------------------------------ risk tiers
# Cut-points are percentiles of the predicted 1-year risk in the held-out test patients.
TIER_PERCENTILES = (60, 90)   # Low < P60 <= Medium < P90 <= High

# ------------------------------------------------------------------ features
# Only information known at the time of the PRIMARY surgery and available in the registry file for every
# primary case. Post-operative items (length of stay, readmissions, death, reoperation flags) are excluded.
# NOT available for primary cases in the registry file: number of operated levels, graft, approach,
# navigation, tobacco, prior surgeries and ODI (these live in the non-op form / PROMs files).
def _bin(name, label, group, col, default=0):
    return dict(name=name, col=col, label=label, group=group, type="binary", default=default)

def _cat(name, label, group, options, default, col=None):
    return dict(name=name, col=col or name, label=label, group=group, type="categorical",
                options=options, default=default)

def _num(name, label, group, lo, hi, default, col=None, step=1.0):
    return dict(name=name, col=col or name, label=label, group=group, type="numeric",
                min=lo, max=hi, default=default, step=step)

G_DEMO, G_DX, G_COM, G_ODI, G_INST, G_PROC = (
    "Demographics", "Diagnosis", "Comorbidities", "ODI (patient-reported)",
    "Institution and payer", "Procedure")

FEATURES = [
    # Demographics
    _num("age", "Age (years)", G_DEMO, 18, 95, 64, col="Age"),
    _cat("sex", "Sex", G_DEMO, ["Male", "Female"], "Male"),
    _cat("race", "Race", G_DEMO, ["White", "Black", "Asian", "Other", "Not reported"], "White"),
    _cat("ethnicity", "Ethnicity", G_DEMO, ["Non-Hispanic", "Hispanic", "Not reported"], "Non-Hispanic"),
    _num("bmi", "BMI (kg/m2)", G_DEMO, 15, 60, 30, col="PatientBMI", step=0.5),
    # Diagnosis
    _bin("hnp_radiculopathy", "Disc herniation / radiculopathy", G_DX, "HNP_Radiculopathy"),
    _bin("spinal_stenosis", "Spinal stenosis", G_DX, "Stenosis"),
    _bin("ddd_spondylosis", "Degenerative disc disease / spondylosis", G_DX, "Spondylolysis"),
    _bin("spondylolisthesis", "Spondylolisthesis (instability)", G_DX, "Spondylolisthesis"),
    _bin("scoliosis", "Scoliosis (deformity)", G_DX, "Scoliosis"),
    _bin("other_diagnosis", "Other lumbar diagnosis", G_DX, "OtherLumdiagnosis"),
    # Comorbidities
    _cat("asa", "ASA class", G_COM, ["1", "2", "3", ">=4", "Not reported"], "2"),
    _cat("diabetes", "Diabetes", G_COM, ["No", "Without complications", "With complications"], "No"),
    _bin("mi", "Myocardial infarction", G_COM, "ccgrp1"),
    _bin("chf", "Congestive heart failure", G_COM, "ccgrp2"),
    _bin("pvd", "Peripheral vascular disease", G_COM, "ccgrp3"),
    _bin("cerebrovascular", "Cerebrovascular disease", G_COM, "ccgrp4"),
    _bin("dementia", "Dementia", G_COM, "ccgrp5"),
    _bin("chronic_pulmonary", "Chronic pulmonary disease", G_COM, "ccgrp6"),
    _bin("rheumatic", "Connective tissue / rheumatic disease", G_COM, "ccgrp7"),
    _bin("liver_disease", "Liver disease", G_COM, "ccgrp9"),
    _bin("paraplegia_hemiplegia", "Paraplegia / hemiplegia", G_COM, "ccgrp12"),
    _bin("renal_disease", "Renal disease", G_COM, "ccgrp13"),
    _bin("cancer", "Cancer (incl. metastatic)", G_COM, "ccgrp14"),
    # ODI: used only if the model was trained with a PROMs file (see README); otherwise ignored
    _num("odi_preop", "Pre-operative ODI (0-100)", G_ODI, 0, 100, 46, col="odi_preop", step=1.0),
    # Institution and payer
    _cat("institution_type", "Institution type", G_INST,
         ["Hospital", "Ambulatory Surgical Center", "Private Practice"], "Hospital", col="InstitutionType"),
    _cat("institution_size", "Institution size", G_INST,
         [">= 400 Beds", "Between 100-399 Beds", "Between 1-99 Beds", "Unknown"], ">= 400 Beds", col="size"),
    _cat("region", "Region", G_INST, ["South", "Midwest", "North East", "West", "Unknown"], "South"),
    _cat("payer", "Payer", G_INST,
         ["Medicare", "Commercial/Private", "Medicaid/Public", "Military", "Workers comp",
          "Self-pay/Uninsured", "Unknown"], "Medicare", col="PayerStatus"),
    # Procedure
    _bin("laminectomy_decompression", "Laminectomy / posterior decompression", G_PROC, "Lamin_Post_Disc"),
    _bin("discectomy", "Discectomy", G_PROC, "Discectomy"),
    _bin("foraminotomy", "Foraminotomy", G_PROC, "Foraminotomy"),
    _bin("plf", "Posterolateral fusion (no interbody)", G_PROC, "PLF"),
    _bin("tlif_plif", "TLIF / PLIF", G_PROC, "TLIF_PLIF"),
    _bin("alif_llif_cage", "ALIF / LLIF cage (no decompression)", G_PROC, "ALIF_LLIF_Cage_NoDecom"),
    _bin("alif_llif_posterior", "ALIF / LLIF + posterior instrumentation", G_PROC, "ALIF_LLIF_Pos_Instru"),
    _bin("instrumentation", "Instrumentation", G_PROC, "Instrumentation"),
    _bin("pelvic_fixation", "Pelvic fixation", G_PROC, "Pelvic_Fixation"),
    _bin("corpectomy", "Corpectomy", G_PROC, "Corpectomy"),
    _bin("insertion", "Interspinous / other device insertion", G_PROC, "Insertion"),
    _bin("arthroplasty", "Lumbar arthroplasty", G_PROC, "Lumbar_Arthroplasty"),
    _bin("removal_hardware", "Removal of hardware", G_PROC, "Removal_Hardware"),
    _bin("other_procedure", "Other lumbar procedure", G_PROC, "OtherProcedure"),
]
GROUP_ORDER = [G_DEMO, G_DX, G_COM, G_ODI, G_INST, G_PROC]
