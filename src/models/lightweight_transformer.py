from transformers import AutoModelForSequenceClassification, AutoTokenizer


def build_tokenizer(model_name: str = "distilbert-base-uncased"):
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def build_model(model_name: str = "distilbert-base-uncased", num_labels: int = 2):
    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
    )
