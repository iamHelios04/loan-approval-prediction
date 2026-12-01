"""Train and evaluate a loan approval classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from pandas.api.types import is_numeric_dtype


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = PROJECT_DIR / "Finance.csv"
REQUIRED_COLUMNS = {
    "Loan_ID",
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area",
    "Loan_Status",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a random forest model to predict loan approval."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to the input CSV (default: Finance.csv beside this script).",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        help="Save the feature importance chart to this path.",
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Display the chart in a graphical window.",
    )
    return parser.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    missing = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if data.empty:
        raise ValueError("Dataset contains no rows.")
    if data["Loan_Status"].isna().any():
        raise ValueError("Loan_Status contains missing values; remove or label those rows.")
    return data


def make_model(data: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame, pd.Series]:
    features = data.drop(columns=["Loan_ID", "Loan_Status"])
    target = data["Loan_Status"].map({"N": 0, "Y": 1})
    if target.isna().any():
        unknown = sorted(data.loc[target.isna(), "Loan_Status"].astype(str).unique())
        raise ValueError(f"Loan_Status must contain only 'Y' or 'N'; found: {unknown}")

    categorical = [
        column for column in features.columns if not is_numeric_dtype(features[column])
    ]
    numerical = [column for column in features.columns if column not in categorical]

    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numerical),
            ("categorical", categorical_pipeline, categorical),
        ]
    )
    model = Pipeline(
        [
            ("preprocess", preprocess),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=5,
                    max_features=0.8,
                    min_samples_split=0.01,
                    class_weight="balanced",
                    random_state=0,
                    n_jobs=1,
                ),
            ),
        ]
    )
    return model, features, target


def main() -> int:
    args = parse_args()
    try:
        data = load_data(args.data)
        model, features, target = make_model(data)
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=0.2,
            random_state=0,
            stratify=target,
        )

        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        print(f"Loaded {len(data)} rows from {args.data}")
        print(f"Training rows: {len(x_train)} | Test rows: {len(x_test)}")
        print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
        print("\nConfusion matrix (actual rows, predicted columns; N then Y):")
        print(confusion_matrix(y_test, predictions, labels=[0, 1]))
        print("\nClassification report:")
        print(classification_report(y_test, predictions, labels=[0, 1], target_names=["N", "Y"], zero_division=0))

        preprocessor = model.named_steps["preprocess"]
        names = preprocessor.get_feature_names_out()
        importances = pd.DataFrame(
            {
                "feature": names,
                "importance": model.named_steps["classifier"].feature_importances_,
            }
        ).sort_values("importance", ascending=True)
        print("Top feature importances:")
        print(importances.tail(10).sort_values("importance", ascending=False).to_string(index=False))

        if args.save_plot or args.show_plot:
            import matplotlib.pyplot as plt

            chart = importances.tail(15)
            fig, axis = plt.subplots(figsize=(10, 6))
            axis.barh(chart["feature"], chart["importance"])
            axis.set(xlabel="Importance", ylabel="Feature", title="Loan approval feature importance")
            fig.tight_layout()
            if args.save_plot:
                args.save_plot.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(args.save_plot, dpi=150, bbox_inches="tight")
                print(f"\nChart saved to {args.save_plot}")
            if args.show_plot:
                plt.show()
            plt.close(fig)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
