# An Uncertainty Attribution Model for Explaining Model Abstention in Clinical Risk Prediction

Source code for the Master of Data Science research project (Universiti Malaya, 2026) of the same title.
When a conformal selective prediction model abstains (its prediction set contains both labels), the case is deferred
to a human. This code redirects Shapley attribution from the predicted probability to two targets that describe the
deferral, an ambiguity score A and an abstention propensity R, and evaluates the resulting explanations by a
set-size faithfulness test, calibration resampling, a cross-hospital shift and a cross-domain replication.

The interactive data product, the Deferral Explainer, is deployed at
<https://deferral-explainer-um.streamlit.app/>; its deployment repository (with the fitted model assets) is
<https://github.com/YANGPEIPEI329/deferral-explainer>.

## Data

The datasets are public and are not redistributed here. Download them into `data/raw/`:

| Dataset | Source |
|---|---|
| Diabetes 130-US Hospitals for Years 1999–2008 | UCI Machine Learning Repository, <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008> |
| PhysioNet/Computing in Cardiology Challenge 2019 (training sets A and B) | <https://physionet.org/content/challenge-2019/> |
| Open University Learning Analytics Dataset (OULAD) | <https://analyse.kmi.open.ac.uk/open_dataset> (also at UCI, <https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset>) |

## Layout

```
data_prep/   build the analysis tables from the raw files
code/        models, conformal prediction, attribution (RO1-RO3), summaries and the app assets
eda/         exploratory analysis (Chapter 4)
figures/     schematic Figure 3.1 and Figure 5.8
app/         Streamlit app (app.py) and the template of the offline version
data/        model-ready tables (not in the repository)
results/     outputs (not in the repository)
```

## Run order

Random seeds are fixed. The scripts in `code/` are run from inside `code/` and read `../data` and write `../results`.

| Step | Scripts | Main outputs in the report |
|---|---|---|
| Data preparation | `data_prep/build_diabetes_tabular.py`, `data_prep/build_sepsis_tabular.py`, `data_prep/build_oulad_tabular.py`, `code/prep_sepsis.py`, `code/prep_oulad.py` | Model-ready tables (Table 3.1) |
| Exploratory analysis | `eda/eda_diabetes_clean.py`, `eda/eda_sepsis_oulad.py`, `eda/verify_table43_from_raw.py` | Figures 4.1–4.9, Tables 4.1–4.4 |
| RO1 | `code/common.py`, `code/ro1_run.py`, `code/ro1_summary.py` | Tables 5.1–5.3, Figures 5.1–5.4 |
| RO2 | `code/ro2_attribution.py`, `code/ro2_analysis.py` | Tables 5.4–5.5, Figures 5.5–5.8 |
| RO3 | `code/ro3_eval.py` (with `--ablation` on Diabetes), `code/ro3_summary.py`, `code/ro3_entropy_check.py`, `code/check_flip_share.py` | Tables 5.6–5.8, Figures 5.9–5.12 |
| Figures from saved results | `code/replot_ro1_ro3.py`, `figures/fig58_redraw.py`, `figures/fig31_research_framework.py` | Figures 5.1, 5.2, 5.11, 5.8 and 3.1 as printed |
| Data product | `code/build_app_assets.py`, `app/app.py`; `code/d5_build_data.py` and `app/demo_template.html` for the offline version | Deferral Explainer (Figure 5.13) |

Example (Diabetes):

```
cd data_prep && python build_diabetes_tabular.py --raw ../data/raw/diabetic_data.csv --outdir ../data
cd ../code
python ro1_run.py --dataset diabetes --data ../data/diabetes_model.csv --out ../results/diabetes
python ro2_attribution.py --dataset diabetes --data ../data/diabetes_model.csv --res ../results/diabetes --out ../results/ro2_diabetes
python ro2_analysis.py --att ../results/ro2_diabetes --data ../data/diabetes_model.csv --res ../results/diabetes --dataset diabetes
python ro3_eval.py --dataset diabetes --data ../data/diabetes_model.csv --res ../results/diabetes --att ../results/ro2_diabetes --out ../results/ro3_diabetes --ablation
```

Each script documents its arguments in its header.

## Requirements

Python 3.13; see `requirements.txt`. The experiments run on a CPU without a GPU.

## Licence

MIT, see `LICENSE`. The datasets keep their own licences and terms of use.
