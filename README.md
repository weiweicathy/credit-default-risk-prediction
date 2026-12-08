# Credit Default Risk Prediction & Customer Screening

**Individual analytics project | Weiwei (Cathy) Xu | McGill University**

A comparative machine learning study on 30,000 historical credit-card accounts, designed to explore how limited review capacity can be allocated using predicted next-month default risk. This is a research prototype for human-led screening, not an automated lending or credit decision system.

## Key findings

- **0.5514 test Average Precision (AP)** and **0.7752 ROC-AUC** for the selected PyTorch neural network.
- Reviewing the highest-risk **20%** of test customers captured **669 of 1,327 actual defaulters (50.4%)** in a retrospective simulation.
- Improved feature representation closed approximately **62%** of the original test AP gap between logistic regression and the neural network; the improved baseline was only 0.0209 AP behind.
- Demographic exclusion had a small impact on AP, but subgroup error differences persisted. Removing sensitive variables alone does not establish fairness.

## Business problem

When manual customer-review resources are limited, a risk ranking may help analysts decide which accounts to review first. This project evaluates discrimination, ranking performance, the cost–benefit trade-off of additional reviews, and subgroup error rates rather than relying on accuracy alone.

## Data & methodology

- UCI Default of Credit Card Clients: 30,000 Taiwanese customers from 2005, 23 predictors and 22.12% default prevalence. [Dataset attribution and license](data/README.md).
- Stratified 60/20/20 train/validation/test split; preprocessing fitted on training data only. Customer ID excluded.
- Logistic regression baseline (R0); a PyTorch multilayer perceptron (MLP) with six experiments varying architecture, dropout, learning rate and class weighting. Model selection and thresholds based on validation data.
- Selected MLP: 128 → 64 → 32 hidden units, ReLU, dropout 0.20, Adam, early stopping, and binary cross-entropy with logits.
- Follow-up logistic regression experiments: one-hot encoded repayment status (R1), then log-transformed amounts (R2). Demographic exclusion and subgroup diagnostics.

![Training and validation results](figures/02_training_experiments.png)

## Model performance

Reported held-out results (6,000 customers; one saved run):

| Model | Average Precision | ROC-AUC | F1 | Brier score ↓ |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression (R0) | 0.4970 | 0.7111 | 0.5017 | 0.1463 |
| Logistic regression (R2) | 0.5305 | 0.7633 | 0.5225 | 0.1381 |
| Selected MLP (R0) | **0.5514** | **0.7752** | **0.5294** | **0.1359** |

![Test precision–recall and ROC curves and confusion matrix](figures/03_test_model_comparison.png)

## Business impact: fixed review capacity

| Review capacity | Accounts reviewed | MLP defaulters found | Recall@k | Lift vs random |
| --- | ---: | ---: | ---: | ---: |
| 10% | 600 | 416 | 31.3% | 3.13× |
| 20% | 1,200 | 669 | 50.4% | 2.52× |

![Screening capacity and recall](figures/04_screening_capacity.png)

At 20% capacity, the MLP finds 31 more defaulters than the initial logistic model and only 10 more than the improved baseline. The extra complexity should be weighed against explainability and operational costs. These are simulated screening outcomes, not realized savings or production results.

## Responsible AI & limitations

- Group diagnostics showed higher false-positive rates for men than women and for older customers. Excluding demographic variables in R2 reduced some gaps but did not eliminate them.
- The study uses one split, one seed and data from one setting in 2005. Follow-up analyses reuse the same holdout and are exploratory, not independent confirmation. The MLP was not re-trained on R2; tree-based models and repeated-seed validation remain future work.
- Any real deployment would require fresh representative data, calibration and cost-sensitive evaluation, human oversight, privacy protections and a fairness/legal review. The historical model is not suitable for automated credit decisions.

## Repository & reproducibility

- [Notebook](credit_default_prediction.ipynb) — full code and original saved outputs, with local paths and student ID removed.
- [Project report (PDF)](reports/project_report.pdf) — original course report with student ID redacted.
- [Figures](figures/) — charts extracted from the notebook's saved outputs.
- [Dataset](data/) — attributed public UCI dataset in CSV format.

From the repository root, using Python 3.11 (recommended):

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook credit_default_prediction.ipynb
```

Restart the kernel and run all cells in order. The notebook uses CUDA, Apple MPS or CPU when available and writes generated outputs to `credit_final_outputs/` (excluded from version control). Saved outputs are from the original Apple MPS run; results may vary with device and library versions. The portfolio packaging retains the original experiments and does not claim a new full training run. The original report describes the test set as used once, but follow-up holdout comparisons should be understood as exploratory.

## Skills demonstrated

Python · pandas · NumPy · scikit-learn · PyTorch · Matplotlib · feature engineering · experimental design · model evaluation · business decision support · responsible AI.
