import torch


def explain_with_attention(model_outputs: dict, input_ids: torch.Tensor, tokenizer, top_k: int = 10) -> list[dict]:
    attentions = model_outputs.get("attentions")
    if not attentions:
        return []

    # Use final layer attention and average over heads for stable token scores.
    final_attn = attentions[-1]  # [batch, heads, seq, seq]
    token_scores = final_attn.mean(dim=1).mean(dim=1)  # [batch, seq]

    explanations = []
    for i in range(token_scores.size(0)):
        ids = input_ids[i].detach().cpu().tolist()
        scores = token_scores[i].detach().cpu().tolist()

        toks = tokenizer.convert_ids_to_tokens(ids)
        pairs = []
        for tok, score in zip(toks, scores):
            if tok in ("[PAD]", "<pad>", "[CLS]", "</s>", "<s>"):
                continue
            pairs.append((tok, float(score)))

        pairs = sorted(pairs, key=lambda x: x[1], reverse=True)[:top_k]
        explanations.append({"top_tokens": pairs})
    return explanations


def explain_top_metadata(metadata_tensor: torch.Tensor, feature_names: list[str], top_k: int = 3) -> list[dict]:
    rows = metadata_tensor.detach().cpu()
    outputs = []
    for i in range(rows.size(0)):
        vals = rows[i].tolist()
        pairs = list(zip(feature_names, [float(v) for v in vals]))
        pairs = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)[:top_k]
        outputs.append({"top_metadata_features": pairs})
    return outputs
