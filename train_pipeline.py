from pathlib import Path
import pickle

import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score

from train import EXPERIMENT_NAME, load_data, split_features_target
from pipeline import create_pipeline


BEST_MODEL_NAME = "random_forest"
BEST_PARAMS = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1}
MODEL_PATH = Path("models/pipeline.pkl")


def train_pipeline():
    df = load_data()
    x_train, x_test, y_train, y_test = split_features_target(df)
    pipeline = create_pipeline(BEST_MODEL_NAME, **BEST_PARAMS)

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="best-model-pipeline"):
        mlflow.log_param("model_name", BEST_MODEL_NAME)
        mlflow.log_params(BEST_PARAMS)
        mlflow.log_param("variant", 11)

        cv_scores = cross_val_score(pipeline, x_train, y_train, cv=5, scoring="f1_macro")
        mlflow.log_metric("cv_f1_macro_mean", cv_scores.mean())
        mlflow.log_metric("cv_f1_macro_std", cv_scores.std())

        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        f1_macro = f1_score(y_test, predictions, average="macro")
        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.log_metric("test_f1_macro", f1_macro)
        mlflow.sklearn.log_model(pipeline, "pipeline")

        MODEL_PATH.parent.mkdir(exist_ok=True)
        with MODEL_PATH.open("wb") as model_file:
            pickle.dump(pipeline, model_file)

    print(f"Saved trained pipeline to {MODEL_PATH}")
    print(f"CV F1 macro: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test F1 macro: {f1_macro:.4f}")
    return pipeline


if __name__ == "__main__":
    train_pipeline()
