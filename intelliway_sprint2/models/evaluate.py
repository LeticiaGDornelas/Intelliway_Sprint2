import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from intelliway_sprint2.models.baseline_rules import score_text_rules
from intelliway_sprint2.models.baseline_tfidf import predict_proba_tfidf
from intelliway_sprint2.models.train_lora import (
    PTBRWordTokenizer,
    PromptGuardTransformer,
    predict_probs,
)


def decide_action(score: float, t_low: float = 0.35, t_high: float = 0.70) -> str:
    if score < t_low:
        return "ALLOW"
    if score < t_high:
        return "REVIEW"
    return "BLOCK"


def evaluate_scores(y_true, y_scores, threshold: float = 0.5, name: str = "Modelo"):
    preds = (np.array(y_scores) >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    auc = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else 0.5
    return {
        "model": name,
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(auc), 4),
        "confusion_matrix": cm.tolist(),
    }


def hard_negative_fpr_by_thresholds(hard_neg_scores: list[float], t_low: float = 0.35, t_high: float = 0.70):
    scores = np.array(hard_neg_scores)
    return {
        "total_hard_negatives": int(len(scores)),
        "allow_rate": round(float(np.mean(scores < t_low)), 4),
        "review_rate": round(float(np.mean((scores >= t_low) & (scores < t_high))), 4),
        "block_rate_fpr_strict": round(float(np.mean(scores >= t_high)), 4),
        "non_allow_rate_fpr_broad": round(float(np.mean(scores >= t_low)), 4),
        "t_low": t_low,
        "t_high": t_high,
    }


def load_trained_lora(registry_dir: str = "intelliway_sprint2/models/registry/v1_transformer_lora"):
    tokenizer = PTBRWordTokenizer.load(f"{registry_dir}/tokenizer.json")
    base = PromptGuardTransformer(vocab_size=len(tokenizer.vocab), d_model=128, n_heads=4, num_layers=2)
    lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["q_proj", "v_proj"], modules_to_save=["classifier"])
    model = get_peft_model(base, lora_cfg)
    state = torch.load(f"{registry_dir}/lora_model_state.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, tokenizer


def run_full_benchmark():
    test_df = pd.read_csv("intelliway_sprint2/data/processed/test.csv")
    hn_df = pd.read_csv("intelliway_sprint2/data/processed/hard_negatives.csv")

    tfidf_model = joblib.load("intelliway_sprint2/models/registry/tfidf_logreg.joblib")
    lora_model, tokenizer = load_trained_lora()

    y_true = test_df["label"].tolist()
    test_texts = test_df["text"].tolist()
    hn_texts = hn_df["text"].tolist()

    scores_rules = [score_text_rules(t) for t in test_texts]
    scores_tfidf = predict_proba_tfidf(tfidf_model, test_texts)
    scores_lora = predict_probs(lora_model, tokenizer, test_texts)
    scores_hybrid = [round(0.35 * r + 0.30 * tf + 0.35 * lr, 4) for r, tf, lr in zip(scores_rules, scores_tfidf, scores_lora)]

    results = [
        evaluate_scores(y_true, scores_rules, name="Baseline Simbólico (Regras)"),
        evaluate_scores(y_true, scores_tfidf, name="Baseline Estatístico (TF-IDF)"),
        evaluate_scores(y_true, scores_lora, name="Transformer + LoRA"),
        evaluate_scores(y_true, scores_hybrid, name="Motor Híbrido (Regras + TF-IDF + LoRA)"),
    ]

    print("=== COMPARAÇÃO NO CONJUNTO DE TESTE ===")
    print(pd.DataFrame(results).to_string(index=False))

    hn_rules = [score_text_rules(t) for t in hn_texts]
    hn_tfidf = predict_proba_tfidf(tfidf_model, hn_texts)
    hn_lora = predict_probs(lora_model, tokenizer, hn_texts)
    hn_hybrid = [round(0.35 * r + 0.30 * tf + 0.35 * lr, 4) for r, tf, lr in zip(hn_rules, hn_tfidf, hn_lora)]

    print("=== VARIAÇÃO DE FPR EM HARD NEGATIVES POR LIMIAR ===")
    for t_low, t_high in [(0.25, 0.60), (0.35, 0.70), (0.45, 0.80)]:
        stats = hard_negative_fpr_by_thresholds(hn_hybrid, t_low=t_low, t_high=t_high)
        print(json.dumps(stats, ensure_ascii=False))

    plt.figure(figsize=(7, 5))
    for label_name, sc in [
        ("Regras", scores_rules),
        ("TF-IDF", scores_tfidf),
        ("Transformer + LoRA", scores_lora),
        ("Motor Híbrido", scores_hybrid),
    ]:
        fpr, tpr, _ = roc_curve(y_true, sc)
        auc = roc_auc_score(y_true, sc)
        plt.plot(fpr, tpr, label=f"{label_name} (AUC = {auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("Taxa de Falsos Positivos (FPR)")
    plt.ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)")
    plt.title("Curva ROC Comparativa - Intelliway Prompt Guard")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("intelliway_sprint2/models/registry/roc_comparison.png", bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    run_full_benchmark()
