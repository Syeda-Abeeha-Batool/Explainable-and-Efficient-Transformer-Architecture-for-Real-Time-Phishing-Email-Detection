from __future__ import annotations

from typing import Dict, List


def _normalize_to_minus1_plus1(score_map: Dict[str, float]) -> Dict[str, float]:
    if not score_map:
        return {}
    vals = list(score_map.values())
    v_min = min(vals)
    v_max = max(vals)
    if v_max == v_min:
        return {k: 0.0 for k in score_map}
    return {k: (2.0 * ((v - v_min) / (v_max - v_min)) - 1.0) for k, v in score_map.items()}


def _token_to_word_map_transformer_scores(transformer_scores: List[dict]) -> Dict[str, float]:
    # Aggregate subword tokens into coarse word units by stripping byte-BPE marker.
    merged: Dict[str, float] = {}
    current_word = ""
    current_scores: List[float] = []

    def flush():
        nonlocal current_word, current_scores
        if current_word:
            merged[current_word.lower()] = sum(current_scores) / len(current_scores)
        current_word = ""
        current_scores = []

    for item in transformer_scores:
        tok = str(item.get("token", "")).strip()
        score = float(item.get("score", 0.0))
        if not tok:
            continue
        if tok.startswith("Ġ") or tok in {"<s>", "</s>", "<pad>"}:
            flush()
            tok = tok.replace("Ġ", "").strip()
            if tok and tok not in {"<s>", "</s>", "<pad>"}:
                current_word = tok
                current_scores = [score]
        else:
            if current_word:
                current_word += tok
                current_scores.append(score)
            else:
                current_word = tok
                current_scores = [score]
    flush()
    return merged


def build_lita_hybrid(
    lime_word_scores: List[dict],
    transformer_token_scores: List[dict],
    alpha: float = 0.5,
    top_k: int = 15,
) -> Dict:
    lime_map = {str(x["word"]).lower(): float(x["score"]) for x in lime_word_scores}
    tr_map = _token_to_word_map_transformer_scores(transformer_token_scores)

    keys = set(lime_map.keys()) | set(tr_map.keys())
    lime_aligned = {k: lime_map.get(k, 0.0) for k in keys}
    tr_aligned = {k: tr_map.get(k, 0.0) for k in keys}

    lime_norm = _normalize_to_minus1_plus1(lime_aligned)
    tr_norm = _normalize_to_minus1_plus1(tr_aligned)

    hybrid = {k: alpha * lime_norm[k] + (1.0 - alpha) * tr_norm[k] for k in keys}
    top = sorted(hybrid.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]

    return {
        "alpha": float(alpha),
        "hybrid_word_scores": [{"word": w, "score": float(s)} for w, s in top],
    }
