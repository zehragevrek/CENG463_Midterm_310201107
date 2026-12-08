# CENG463 Take-Home Midterm — 310201107

## Data
- Classification (Q1, Q2, Q4, Q5): UCI Bank Marketing, `bank-full.csv`, included in `data/`.
  Source: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/222/bank+marketing
  (Moro, Rita & Cortez, 2014, https://doi.org/10.24432/C5K306), licence CC BY 4.0.
- Regression (Q3): California Housing, loaded with `sklearn.datasets.fetch_california_housing`
  (downloaded automatically on the first run of Q3; internet access is needed once).

## Reproduce
```bash
python -m venv .venv
source .venv/bin/activate      
pip install -r requirements.txt
cd notebooks
jupyter notebook               # run Q1, Q2, Q3, Q4, Q5 in this order 
```
Order matters for the classification study:
- Q1 saves the split indices that Q2, Q4 and Q5 check.
- Q4 reads the Naive Bayes settings chosen in Q2 (`results/q2_best_params.json`).
- Q5 reads the finalized settings of Q2 and Q4 (`results/q2_best_params.json`, `results/q4_best_params.json`),
  writes the frozen configuration (`results/q5_frozen_config.json`) and only then evaluates the test partition.

All random procedures use seed 42 (`SEED` in `notebooks/common.py`).
Tables (CSV + LaTeX) and figures (PNG + PDF) are written to `results/`.
`results/environment_q*.txt` record the Python and library versions and the number of CPU cores.

## Test-set use
The test partition of the classification data is predicted only in the last part of `Q5.ipynb`,
after the frozen configuration and selection rule have been written to disk. The test partition
of the regression data is predicted only in part (f) of `Q3.ipynb`.

## Layout
```
data/bank-full.csv        input data for Q1, Q2, Q4 and Q5 (UCI Bank Marketing, see above)
notebooks/common.py       shared cleaning, split, preprocessing and model factories (Q1, Q2, Q4, Q5)
notebooks/Q1.ipynb        Question 1 (data audit, split, pipeline, leakage demonstration)
notebooks/Q2.ipynb        Question 2 (finalized settings saved to results/q2_best_params.json)
notebooks/Q3.ipynb        Question 3 (regression, California Housing)
notebooks/Q4.ipynb        Question 4 (trees and ensembles; settings saved to results/q4_best_params.json)
notebooks/Q5.ipynb        Question 5 (robustness, bootstrap, multi-criteria selection, final test evaluation)
results/                  generated tables and figures
```
