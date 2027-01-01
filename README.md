# Lead-wise CNN for VT versus SVT-A in 12-lead ECGs

Research code accompanying *Explainable lead-wise morphology learning for VT versus SVT-A discrimination in 12-lead ECGs*.

The classifier processes each ECG lead through two convolutional blocks and combines the 12 branches before global average pooling and softmax classification. The positive class is ventricular tachycardia (VT, 1). The negative class is supraventricular tachycardia with aberrancy (SVT-A, 0). The study is a retrospective, single-center analysis. Clinical use has not been validated.

**Reproducibility status.** This repository preserves the supplied CNN/SHAP script and adds tools for checking the data and reported arithmetic. The script cuts consecutive 500-sample windows. The manuscript describes 5,683 R-peak-centered beats. 

## Start with the checks

Use Python 3.12 in a fresh virtual environment. From the repository root, run the following commands. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell instead of the second line.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/check_results.py
```

The last command checks the arithmetic in manuscript Tables 4–6. It reads no ECGs and performs no inference. The tests generate temporary random numbers and require no human data.

## Inspect the companion dataset

The separate dataset is titled *data*. Extract it into a sibling folder named `WCT_data` so that `../WCT_data/data/p1.mat` and `../WCT_data/SHA256SUMS` exist. Keep this folder outside Git.



| Label | Record IDs | Fixed windows | Fully finite fixed windows |
| --- | ---: | ---: | ---: |
| SVT-A | 28 | 1,772 | 1,741 |
| VT | 7 | 754 | 478 |
| Total | 35 | 2,526 | 2,219 |



## Files and outputs

- [cnnonly_shap_complete_py36.py](cnnonly_shap_complete_py36.py) is the original unmodified analysis script. It reads `rec` and a two-column `label.csv` with record stems and diagnoses. It writes metadata, caches, HDF5 models and fold metrics. Optional SHAP output includes figures, CSV summaries and attribution arrays.
- [tools/audit_ecg.py](tools/audit_ecg.py) validates the MAT fields and compares embedded diagnoses with the label file. It never rewrites the input.
- [tools/check_results.py](tools/check_results.py) also accepts `--fold-metrics PATH` for a new LOPO run. It pools confusion counts and uses strict majority voting on single-class folds. A tie suppresses the patient summary. Confirm that every expected patient appears once. Individual LOPO folds lack one class, so their AUROCs cannot be averaged to recover pooled AUROC.
- [tools/refresh_manifest.py](tools/refresh_manifest.py) updates an extracted copy after edits to documentation or citation metadata. Run `python tools/refresh_manifest.py ../WCT_data` followed by the checksum audit. It refuses changes to signals, analytical CSVs or the file list.


## Citation and permissions

See [CITATION.cff](CITATION.cff) for software attribution. Cite the exact dataset version separately. This review version does not grant a software or data license. Keep clinical files, local paths, results and model artifacts out of commits, issues and pull requests.
