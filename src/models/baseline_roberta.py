from transformers import RobertaForSequenceClassification, RobertaTokenizer


def build_tokenizer(model_name: str = "roberta-base") -> RobertaTokenizer:
    return RobertaTokenizer.from_pretrained(model_name)


def build_model(model_name: str = "roberta-base", num_labels: int = 2) -> RobertaForSequenceClassification:
    return RobertaForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
