# SpineRisk: Clinical-Only, Cause-Specific Prediction of Lumbar Spine Reoperation

Main model development and research analysis repository for prediction of 1-year reoperation risk following primary lumbar spine surgery using structured registry variables. Includes the original Random Survival Forest training pipeline, cause classifier, data preparation, configuration, and inference/SHAP analysis utilities. The Streamlit app is maintained separately.

Research prototype only; not for clinical decisions. No external validation is claimed by the supplied code.

## Files
- train_model.py: main training script, internal hold-out evaluation, cause classifier, and model artifact generation.
- prep.py: registry preparation and predictor encoding.
- config.py: feature definitions, outcome rules, and cause mapping.
- engine.py: model inference and SHAP analysis after training.
- requirements.txt: original dependency pins.

All Python source files and dependency pins are unchanged from the supplied project.

## Run the training analysis
Use Python 3.12 as suggested in the original project README and an authorized registry dataset. Example:

    pip install -r requirements.txt
    python train_model.py --registry LumbarQ12026v2_1.csv --cohort PROM_ODI_Cohort.csv --out artifacts

The optional cohort file restricts the analysis to its PersonKeys. The optional --proms argument adds preoperative ODI when available. The source defines first reoperation within 364 days and exclusion rules for certain planned staged procedures; review config.py and prep.py against the study protocol. The classifier reports only cause categories with sufficient recorded events. The script uses a grouped patient hold-out and fixed model hyperparameters. The training code also generates model files and SHAP-background centroids in artifacts/.

No patient-level data, trained models, saved performance outputs, or Streamlit UI are included. Keep registry data, fitted models, and derived results private unless the relevant data-use agreement and institution authorize publication. The original pinned environment was not installed or tested here; the data-dependent analysis was not rerun. The code has been syntax-checked.

No software license is selected in this package.
