# Loan Approval Prediction

This Python project predicts the recorded outcome of a loan application using a random forest classifier. It uses features such as credit history, applicant and co-applicant income, loan amount, loan term, and property area to predict approval (`Y`) or denial (`N`).

## Dataset

[`Finance.csv`](Finance.csv) contains **614 labeled applications** with 422 approvals and 192 denials. The script uses `Loan_Status` as the target and excludes `Loan_ID` from the model inputs.

| Fields | What they describe |
| --- | --- |
| `ApplicantIncome`, `CoapplicantIncome` | Income reported by the applicant and co-applicant |
| `LoanAmount`, `Loan_Amount_Term`, `Credit_History` | Loan details and recorded credit history |
| `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `Property_Area` | Applicant and property characteristics |

## Model and evaluation

1. Load the CSV with pandas and validate the required columns and target labels.
2. Use a stratified 80/20 split with a fixed random seed. The training set contains 491 applications and the test set contains 123.
3. Fit preprocessing on the training set. Fill missing numeric values with the median, fill missing categorical values with the most frequent category, and one-hot encode categorical features.
4. Train a scikit-learn random forest with 300 trees, a maximum depth of 5, and balanced class weights. Evaluate it on the held-out test set.
5. Report accuracy, a confusion matrix, per-class precision and recall, and feature importances. Credit history ranked highest in the fitted model's feature importance.

### Test results

The model correctly classified **98 of 123 applications**, for **79.67% accuracy**.

| Actual outcome | Predicted denied | Predicted approved | Recall |
| --- | ---: | ---: | ---: |
| Denied | 16 | 22 | 42.11% |
| Approved | 3 | 82 | 96.47% |

Results describe a single split of the included dataset. The model missed 22 of 38 denials, and its performance on future applications and across demographic groups has not been evaluated. This is a learning project using historical outcomes.

## Project files

| File | Purpose |
| --- | --- |
| [`finance.py`](finance.py) | Loads the data, trains the model, and reports metrics |
| [`Finance.csv`](Finance.csv) | Included application dataset |
| [`requirements.txt`](requirements.txt) | Python dependencies for training and plotting |

## Requirements

- Python 3.9 or newer
- Packages listed in `requirements.txt`

## Run it

Open a terminal in the project directory. Create and activate a virtual environment, then install the dependencies.

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python finance.py
```

### Windows PowerShell

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python finance.py
```

### Windows Command Prompt

```bat
py -3 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python finance.py
```

The CSV is found relative to `finance.py`, so you can launch the script from another working directory too. To use a different CSV, pass its path:

```bash
python finance.py --data path/to/another_dataset.csv
```

Use Matplotlib to save or display the feature importance chart:

```bash
python finance.py --save-plot feature_importance.png
python finance.py --show-plot
```
