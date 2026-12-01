# Loan Approval Prediction

A small, reproducible machine learning project that trains a random forest classifier on `Finance.csv` to predict loan approval (`Y` or `N`). The dataset is included in this repository.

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

The script prints evaluation metrics and the most important features. It does not open a chart window by default. Save a chart or display one with:

```bash
python finance.py --save-plot feature_importance.png
python finance.py --show-plot
```

## What the script does

1. Checks that the input CSV has the expected loan data columns.
2. Splits the data into stratified training and test sets.
3. Imputes missing values and one-hot encodes categories inside a scikit-learn pipeline.
4. Trains a seeded random forest and reports accuracy, a confusion matrix, and a classification report.

The reported test metrics are for this dataset and split; they should not be treated as a guarantee of performance on future loan applications.
