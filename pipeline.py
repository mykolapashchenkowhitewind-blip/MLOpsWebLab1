from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def create_pipeline(model_name: str = "decision_tree", **params) -> Pipeline:
    """Create a scikit-learn Pipeline for variant 11 metro classification."""
    if model_name == "decision_tree":
        classifier = DecisionTreeClassifier(random_state=42, **params)
        steps = [("classifier", classifier)]
    elif model_name == "random_forest":
        classifier = RandomForestClassifier(random_state=42, n_jobs=-1, **params)
        steps = [("classifier", classifier)]
    elif model_name == "knn":
        classifier = KNeighborsClassifier(**params)
        steps = [("scaler", StandardScaler()), ("classifier", classifier)]
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    return Pipeline(steps)


if __name__ == "__main__":
    for name in ("decision_tree", "random_forest", "knn"):
        pipe = create_pipeline(name)
        print(f"{name}: {list(pipe.named_steps.keys())}")
