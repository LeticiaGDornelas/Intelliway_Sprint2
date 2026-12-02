import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def train_tfidf_baseline(
    train_path: str = "intelliway_sprint2/data/processed/train.csv",
    model_out: str = "intelliway_sprint2/models/registry/tfidf_logreg.joblib",
):
    train_df = pd.read_csv(train_path)
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, lowercase=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipe.fit(train_df["text"], train_df["label"])
    joblib.dump(pipe, model_out)
    print(f"Baseline TF-IDF salvo em {model_out}")
    return pipe


def predict_proba_tfidf(model, texts: list[str]) -> list[float]:
    return model.predict_proba(texts)[:, 1].tolist()


if __name__ == "__main__":
    train_tfidf_baseline()
