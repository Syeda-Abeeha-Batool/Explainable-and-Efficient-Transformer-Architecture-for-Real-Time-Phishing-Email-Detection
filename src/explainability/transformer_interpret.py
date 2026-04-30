from __future__ import annotations

from typing import Dict, List

from transformers_interpret import SequenceClassificationExplainer


def explain_with_transformers_interpret(text: str, model, tokenizer, class_names: List[str] | None = None, num_features: int = 15,) -> Dict:
    if class_names is None:
        class_names = ["legitimate", "phishing"]

    cls_explainer = SequenceClassificationExplainer(model, tokenizer)
    raw_scores = cls_explainer(str(text))
    # raw_scores is typically list[(token, attribution)]
    token_scores = [{"token": str(tok), "score": float(score)} for tok, score in raw_scores]

    sorted_scores = sorted(token_scores, key=lambda x: abs(x["score"]), reverse=True)
    top_scores = sorted_scores[:num_features]

    predicted_idx = int(cls_explainer.predicted_class_index)
    predicted_name = (
        class_names[predicted_idx]
        if 0 <= predicted_idx < len(class_names)
        else str(cls_explainer.predicted_class_name)
    )

    return {
        "predicted_label_index": predicted_idx,
        "predicted_label_name": predicted_name,
        "token_scores": token_scores,
        "top_token_scores": top_scores,
    }
