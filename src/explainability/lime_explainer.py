from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from lime.lime_text import LimeTextExplainer


def make_lime_predict_proba(model, tokenizer, device, max_length: int):
    """Create a LIME-compatible predict_proba callable for binary classification."""

    def predict_proba(texts: List[str]) -> np.ndarray:
        model.eval()
        probs = []
        with torch.no_grad():
            for text in texts:
                enc = tokenizer(str(text), truncation=True, padding="max_length", max_length=max_length, return_tensors="pt",)
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                p = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                probs.append(p)
        return np.array(probs)

    return predict_proba


def explain_with_lime(text: str, model, tokenizer, device, max_length: int, class_names: List[str] | None = None, num_features: int = 15,) -> Dict:
    if class_names is None:
        class_names = ["legitimate", "phishing"]

    predict_proba = make_lime_predict_proba(model, tokenizer, device, max_length)
    explainer = LimeTextExplainer(class_names=class_names)
    exp = explainer.explain_instance(
        str(text),
        predict_proba,
        num_features=num_features,
        top_labels=1,
    )

    top_label = exp.top_labels[0]
    scored_words: List[Tuple[str, float]] = exp.as_list(label=top_label)
    return {
        "predicted_label_index": int(top_label),
        "predicted_label_name": class_names[int(top_label)],
        "word_scores": [{"word": w, "score": float(s)} for w, s in scored_words],
    }
