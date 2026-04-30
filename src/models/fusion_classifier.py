import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class FusionTransformerClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        metadata_dim: int,
        num_labels: int = 2,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder_config = AutoConfig.from_pretrained(model_name, output_attentions=True)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.encoder_config)
        self.metadata_dim = metadata_dim
        self.num_labels = num_labels

        text_hidden = int(self.encoder_config.hidden_size)
        fusion_dim = text_hidden + metadata_dim

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        metadata_feats: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            pooled_text = out.last_hidden_state[:, 0, :]
        elif hasattr(out, "pooler_output") and out.pooler_output is not None:
            pooled_text = out.pooler_output
        else:
            raise RuntimeError("Encoder output does not contain a usable pooled representation.")

        fused = torch.cat([pooled_text, metadata_feats], dim=1)
        logits = self.classifier(fused)

        payload = {
            "logits": logits,
            "attentions": out.attentions,
            "pooled_text": pooled_text,
        }

        if labels is not None:
            payload["loss"] = self.loss_fn(logits, labels)
        return payload
