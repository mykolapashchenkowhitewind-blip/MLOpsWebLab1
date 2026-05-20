from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from create_dataset import create_and_save_dataset
from pipeline import create_pipeline


DATA_PATH = Path("data/raw/metro_transport.csv")
TARGET_COLUMN = "status"
EXPERIMENT_NAME = "variant-11-metro-transport"


EXPERIMENTS = [
    ("decision_tree", {"max_depth": 3, "min_samples_leaf": 5}),
    ("decision_tree", {"max_depth": 5, "min_samples_leaf": 3}),
    ("decision_tree", {"max_depth": None, "min_samples_leaf": 1}),
    ("random_forest", {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 2}),
    ("random_forest", {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1}),
    ("knn", {"n_neighbors": 5, "weights": "uniform"}),
    ("knn", {"n_neighbors": 9, "weights": "distance"}),
]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        create_and_save_dataset(path)
    return pd.read_csv(path)


def split_features_target(df: pd.DataFrame):
    x = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)


def train_model(model_name: str, params: dict) -> dict:
    df = load_data()
    x_train, x_test, y_train, y_test = split_features_target(df)
    pipeline = create_pipeline(model_name, **params)

    run_name = f"{model_name}-{params}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("model_name", model_name)
        mlflow.log_params(params)
        mlflow.log_param("dataset", "Synthetic Transport/Metro Dataset")
        mlflow.log_param("variant", 11)
        mlflow.log_param("train_rows", len(x_train))
        mlflow.log_param("test_rows", len(x_test))

        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision_macro": precision_score(y_test, predictions, average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, predictions, average="macro", zero_division=0),
            "f1_macro": f1_score(y_test, predictions, average="macro", zero_division=0),
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, "model")

    return {"model_name": model_name, "params": params, **metrics}


def run_all_experiments() -> pd.DataFrame:
    mlflow.set_experiment(EXPERIMENT_NAME)
    results = [train_model(model_name, params) for model_name, params in EXPERIMENTS]
    results_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    Path("models").mkdir(exist_ok=True)
    results_df.to_csv("models/experiment_results.csv", index=False)
    print(results_df)
    return results_df


if __name__ == "__main__":
    run_all_experiments()
