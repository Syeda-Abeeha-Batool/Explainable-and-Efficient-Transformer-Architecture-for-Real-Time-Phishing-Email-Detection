<<<<<<< HEAD
# Explainable and Efficient Transformer for Phishing Email Detection

This project is based on the paper **"An explainable transformer-based model for phishing email detection: A large language model approach"** and extends it using your proposed improvements from `22i0467_22i0529_AI_C.pdf`.

The goal is:
- Reproduce the **baseline** (fine-tuned RoBERTa + LITA explanation).
- Implement the **improved system** (lightweight, privacy-aware, deployment-ready, real-time friendly).

---

## 1) Project Objectives

### Baseline (from base paper)
- Fine-tune `RoBERTa` for phishing email classification.
- Use text preprocessing and class balancing.
- Compare imbalanced vs balanced training setup.
- Explain predictions using:
  - `LIME`
  - `Transformers Interpret`
  - Hybrid `LITA` (combined attribution)

### Improvements (your proposed work)
- Replace heavy RoBERTa with a lightweight transformer (e.g., DistilBERT / TinyBERT / MiniLM).
- Remove expensive post-hoc LIME in real-time mode; use attention-based intrinsic explanation.
- Add privacy-preserving masking before model input.
- Add metadata features (URL presence, domain mismatch, HTML/form indicators) with text embedding fusion.
- Add deployment metrics (latency, throughput, explanation overhead), not only accuracy/F1.

---

## 2) Datasets to Download

## Primary Baseline Dataset
- **Kaggle: Phishing Email Detection**
- Link: [https://www.kaggle.com/datasets/subhajournal/phishingemails](https://www.kaggle.com/datasets/subhajournal/phishingemails)
- Expected columns: email text + label (safe/legitimate vs phishing)

## Optional Extra Datasets (for robustness and future extension)
- **Nazario phishing corpus** (for phishing text diversity)
- **Enron emails** (for legitimate email diversity)
- (Optional) additional phishing/spam benchmarks for cross-dataset testing

> Keep baseline experiments on the Kaggle dataset first to stay aligned with the base paper.

---

## 3) Recommended File Structure

```text
project-root/
├─ README.md
├─ requirements.txt
├─ data/
│  ├─ raw/
│  │  ├─ phishingemails.csv
│  │  └─ (other downloaded datasets)
│  ├─ interim/
│  │  ├─ cleaned.csv
│  │  ├─ train.csv
│  │  ├─ val.csv
│  │  ├─ test.csv
│  │  └─ balanced_train.csv
│  └─ processed/
│     ├─ tokenized/
│     └─ feature_tables/
├─ notebooks/
│  ├─ 01_data_analysis.ipynb
│  ├─ 02_baseline_training.ipynb
│  ├─ 03_explainability_baseline.ipynb
│  └─ 04_improved_model.ipynb
├─ src/
│  ├─ config.py
│  ├─ utils/
│  │  ├─ seed.py
│  │  ├─ io.py
│  │  └─ metrics.py
│  ├─ data/
│  │  ├─ preprocess.py
│  │  ├─ split_balance.py
│  │  ├─ privacy_masking.py
│  │  └─ metadata_features.py
│  ├─ models/
│  │  ├─ baseline_roberta.py
│  │  ├─ lightweight_transformer.py
│  │  └─ fusion_classifier.py
│  ├─ explainability/
│  │  ├─ lime_explainer.py
│  │  ├─ transformer_interpret.py
│  │  ├─ lita.py
│  │  └─ attention_explainer.py
│  ├─ train/
│  │  ├─ train_baseline.py
│  │  ├─ train_improved.py
│  │  └─ evaluate.py
│  └─ inference/
│     ├─ predict.py
│     └─ benchmark.py
├─ outputs/
│  ├─ checkpoints/
│  ├─ logs/
│  ├─ figures/
│  └─ reports/
│     ├─ baseline_results.md
│     └─ improved_results.md
└─ scripts/
   ├─ run_baseline.ps1
   ├─ run_improved.ps1
   └─ benchmark.ps1
```

---

## 4) End-to-End Plan (From Scratch)

## Phase A: Environment Setup
1. Create virtual environment.
2. Install core packages:
   - `torch`
   - `transformers`
   - `datasets`
   - `scikit-learn`
   - `pandas`, `numpy`
   - `matplotlib`, `seaborn`
   - `lime` (for baseline explainability)
   - `beautifulsoup4`, `regex`
3. Set reproducibility seed (`42`) for Python, NumPy, PyTorch.

---

## Phase B: Baseline Implementation (Must complete first)

### Step B1: Data Preparation
1. Load Kaggle phishing dataset.
2. Remove null rows from email body.
3. Clean text:
   - lowercase
   - remove HTML tags
   - normalize whitespace
   - remove `\r`
4. Split before balancing:
   - train 64%
   - val 16%
   - test 20%

### Step B2: Handle Imbalance (Baseline-matching)
1. Apply synonym replacement augmentation on phishing class in **train set only**.
2. Use replacement ratio around `0.2`.
3. Keep random seed fixed (`42`).
4. Create balanced train set.

### Step B3: Train Baseline RoBERTa
1. Tokenizer: `RobertaTokenizer`.
2. Max sequence length: `512`.
3. Model: `RobertaForSequenceClassification`.
4. Typical baseline hyperparameters from paper:
   - optimizer: `AdamW`
   - learning rate: `2e-5`
   - epochs: `5`
   - train batch size: `32`
   - test batch size: `64`

### Step B4: Baseline Evaluation
Report:
- accuracy
- precision / recall / F1
- confusion matrix
- ROC-AUC
- train/val/test loss curves

### Step B5: Baseline Explainability
1. Run `LIME` explanation for selected test emails.
2. Run `Transformers Interpret`.
3. Build `LITA`:
   - align token/word scores
   - normalize to same range
   - weighted combine (`alpha = 0.5`)
4. Save visual explanations and top contributing words.

---

## Phase C: Improved Methodology (Your Main Contribution)

### Step C1: Lightweight Transformer Backbone
- Replace RoBERTa with one:
  - `DistilBERT` (good first choice),
  - or `TinyBERT` / `MiniLM`.
- Keep training pipeline similar for fair comparison.

### Step C2: Privacy-Preserving Preprocessing
Before tokenization, mask sensitive content using regex:
- email addresses -> `<EMAIL>`
- phone numbers -> `<PHONE>`
- card/account numbers -> `<NUM_SENSITIVE>`
- personal IDs (pattern-based) -> `<ID>`

Store both:
- masked text (for training/inference)
- original text (restricted, optional, not used in model input)

### Step C3: Multi-Feature Fusion
Extract lightweight metadata features:
- URL count/presence
- mismatch between sender domain and body URLs
- number of HTML tags
- presence of `<form>`, suspicious keywords, obfuscation markers

Fuse with transformer embedding:
- text embedding from `[CLS]` (or equivalent pooled output)
- concatenate with metadata vector
- pass into small MLP classifier

### Step C4: Intrinsic Explainability
Replace costly LIME for real-time mode:
- use attention scores or gradient-attention combination from model forward pass
- expose top tokens + top metadata features for each prediction

### Step C5: Deployment-Oriented Evaluation
In addition to classification metrics, report:
- average inference latency (ms/email)
- throughput (emails/sec)
- peak memory usage
- explanation overhead time

Compare:
- **Baseline RoBERTa + LITA**
- **Improved lightweight fusion model**

---

## 5) Suggested Experiment Matrix

Run at least these experiments:
1. Baseline RoBERTa (text only) - imbalanced
2. Baseline RoBERTa (text only) - balanced
3. Lightweight transformer (text only)
4. Lightweight transformer + privacy masking
5. Lightweight transformer + metadata fusion
6. Final improved model + intrinsic explanation + deployment metrics

---

## 6) Expected Deliverables

- Reproducible baseline implementation.
- Clear list of baseline limitations (mapped to fixes).
- Improved architecture implementation.
- Result comparison table:
  - Accuracy / F1 / AUC
  - Latency / Throughput / Memory
  - Explainability overhead
- Final report figures:
  - confusion matrix
  - ROC curves
  - explanation examples
  - bar chart comparing baseline vs improved system

---

## 7) Limitation-to-Improvement Mapping (Quick View)

- **Large model (RoBERTa 125M)** -> lightweight transformer backbone  
- **LIME explanation delay** -> intrinsic attention-based explanation  
- **High compute and memory overhead** -> compressed model + no perturbation-heavy XAI in real-time  
- **No privacy processing** -> regex-based sensitive data masking  
- **Text-only features** -> metadata + text embedding fusion  
- **No deployment metrics** -> add latency/throughput/overhead benchmarking  

---

## 8) Practical Execution Order

1. Implement and verify baseline first.
2. Freeze baseline results in `outputs/reports/baseline_results.md`.
3. Add one improvement at a time (ablation-style).
4. Evaluate after each change.
5. Build final improved pipeline and benchmark.
6. Write final comparison and conclusion.

This order will make your final thesis/report stronger because each improvement is measurable and directly linked to a baseline limitation.
=======
# Explainable and Efficient Transformer for Phishing Email Detection

This project is based on the paper **"An explainable transformer-based model for phishing email detection: A large language model approach"** and extends it using your proposed improvements from `22i0467_22i0529_AI_C.pdf`.

The goal is:
- Reproduce the **baseline** (fine-tuned RoBERTa + LITA explanation).
- Implement the **improved system** (lightweight, privacy-aware, deployment-ready, real-time friendly).

---

## 1) Project Objectives

### Baseline (from base paper)
- Fine-tune `RoBERTa` for phishing email classification.
- Use text preprocessing and class balancing.
- Compare imbalanced vs balanced training setup.
- Explain predictions using:
  - `LIME`
  - `Transformers Interpret`
  - Hybrid `LITA` (combined attribution)

### Improvements (your proposed work)
- Replace heavy RoBERTa with a lightweight transformer (e.g., DistilBERT / TinyBERT / MiniLM).
- Remove expensive post-hoc LIME in real-time mode; use attention-based intrinsic explanation.
- Add privacy-preserving masking before model input.
- Add metadata features (URL presence, domain mismatch, HTML/form indicators) with text embedding fusion.
- Add deployment metrics (latency, throughput, explanation overhead), not only accuracy/F1.

---

## 2) Datasets to Download

## Primary Baseline Dataset
- **Kaggle: Phishing Email Detection**
- Link: [https://www.kaggle.com/datasets/subhajournal/phishingemails](https://www.kaggle.com/datasets/subhajournal/phishingemails)
- Expected columns: email text + label (safe/legitimate vs phishing)

## Optional Extra Datasets (for robustness and future extension)
- **Nazario phishing corpus** (for phishing text diversity)
- **Enron emails** (for legitimate email diversity)
- (Optional) additional phishing/spam benchmarks for cross-dataset testing

> Keep baseline experiments on the Kaggle dataset first to stay aligned with the base paper.

---

## 3) Recommended File Structure

```text
project-root/
├─ README.md
├─ requirements.txt
├─ data/
│  ├─ raw/
│  │  ├─ phishingemails.csv
│  │  └─ (other downloaded datasets)
│  ├─ interim/
│  │  ├─ cleaned.csv
│  │  ├─ train.csv
│  │  ├─ val.csv
│  │  ├─ test.csv
│  │  └─ balanced_train.csv
│  └─ processed/
│     ├─ tokenized/
│     └─ feature_tables/
├─ notebooks/
│  ├─ 01_data_analysis.ipynb
│  ├─ 02_baseline_training.ipynb
│  ├─ 03_explainability_baseline.ipynb
│  └─ 04_improved_model.ipynb
├─ src/
│  ├─ config.py
│  ├─ utils/
│  │  ├─ seed.py
│  │  ├─ io.py
│  │  └─ metrics.py
│  ├─ data/
│  │  ├─ preprocess.py
│  │  ├─ split_balance.py
│  │  ├─ privacy_masking.py
│  │  └─ metadata_features.py
│  ├─ models/
│  │  ├─ baseline_roberta.py
│  │  ├─ lightweight_transformer.py
│  │  └─ fusion_classifier.py
│  ├─ explainability/
│  │  ├─ lime_explainer.py
│  │  ├─ transformer_interpret.py
│  │  ├─ lita.py
│  │  └─ attention_explainer.py
│  ├─ train/
│  │  ├─ train_baseline.py
│  │  ├─ train_improved.py
│  │  └─ evaluate.py
│  └─ inference/
│     ├─ predict.py
│     └─ benchmark.py
├─ outputs/
│  ├─ checkpoints/
│  ├─ logs/
│  ├─ figures/
│  └─ reports/
│     ├─ baseline_results.md
│     └─ improved_results.md
└─ scripts/
   ├─ run_baseline.ps1
   ├─ run_improved.ps1
   └─ benchmark.ps1
```

---

## 4) End-to-End Plan (From Scratch)

## Phase A: Environment Setup
1. Create virtual environment.
2. Install core packages:
   - `torch`
   - `transformers`
   - `datasets`
   - `scikit-learn`
   - `pandas`, `numpy`
   - `matplotlib`, `seaborn`
   - `lime` (for baseline explainability)
   - `beautifulsoup4`, `regex`
3. Set reproducibility seed (`42`) for Python, NumPy, PyTorch.

---

## Phase B: Baseline Implementation (Must complete first)

### Step B1: Data Preparation
1. Load Kaggle phishing dataset.
2. Remove null rows from email body.
3. Clean text:
   - lowercase
   - remove HTML tags
   - normalize whitespace
   - remove `\r`
4. Split before balancing:
   - train 64%
   - val 16%
   - test 20%

### Step B2: Handle Imbalance (Baseline-matching)
1. Apply synonym replacement augmentation on phishing class in **train set only**.
2. Use replacement ratio around `0.2`.
3. Keep random seed fixed (`42`).
4. Create balanced train set.

### Step B3: Train Baseline RoBERTa
1. Tokenizer: `RobertaTokenizer`.
2. Max sequence length: `512`.
3. Model: `RobertaForSequenceClassification`.
4. Typical baseline hyperparameters from paper:
   - optimizer: `AdamW`
   - learning rate: `2e-5`
   - epochs: `5`
   - train batch size: `32`
   - test batch size: `64`

### Step B4: Baseline Evaluation
Report:
- accuracy
- precision / recall / F1
- confusion matrix
- ROC-AUC
- train/val/test loss curves

### Step B5: Baseline Explainability
1. Run `LIME` explanation for selected test emails.
2. Run `Transformers Interpret`.
3. Build `LITA`:
   - align token/word scores
   - normalize to same range
   - weighted combine (`alpha = 0.5`)
4. Save visual explanations and top contributing words.

---

## Phase C: Improved Methodology (Your Main Contribution)

### Step C1: Lightweight Transformer Backbone
- Replace RoBERTa with one:
  - `DistilBERT` (good first choice),
  - or `TinyBERT` / `MiniLM`.
- Keep training pipeline similar for fair comparison.

### Step C2: Privacy-Preserving Preprocessing
Before tokenization, mask sensitive content using regex:
- email addresses -> `<EMAIL>`
- phone numbers -> `<PHONE>`
- card/account numbers -> `<NUM_SENSITIVE>`
- personal IDs (pattern-based) -> `<ID>`

Store both:
- masked text (for training/inference)
- original text (restricted, optional, not used in model input)

### Step C3: Multi-Feature Fusion
Extract lightweight metadata features:
- URL count/presence
- mismatch between sender domain and body URLs
- number of HTML tags
- presence of `<form>`, suspicious keywords, obfuscation markers

Fuse with transformer embedding:
- text embedding from `[CLS]` (or equivalent pooled output)
- concatenate with metadata vector
- pass into small MLP classifier

### Step C4: Intrinsic Explainability
Replace costly LIME for real-time mode:
- use attention scores or gradient-attention combination from model forward pass
- expose top tokens + top metadata features for each prediction

### Step C5: Deployment-Oriented Evaluation
In addition to classification metrics, report:
- average inference latency (ms/email)
- throughput (emails/sec)
- peak memory usage
- explanation overhead time

Compare:
- **Baseline RoBERTa + LITA**
- **Improved lightweight fusion model**

---

## 5) Suggested Experiment Matrix

Run at least these experiments:
1. Baseline RoBERTa (text only) - imbalanced
2. Baseline RoBERTa (text only) - balanced
3. Lightweight transformer (text only)
4. Lightweight transformer + privacy masking
5. Lightweight transformer + metadata fusion
6. Final improved model + intrinsic explanation + deployment metrics

---

## 6) Expected Deliverables

- Reproducible baseline implementation.
- Clear list of baseline limitations (mapped to fixes).
- Improved architecture implementation.
- Result comparison table:
  - Accuracy / F1 / AUC
  - Latency / Throughput / Memory
  - Explainability overhead
- Final report figures:
  - confusion matrix
  - ROC curves
  - explanation examples
  - bar chart comparing baseline vs improved system

---

## 7) Limitation-to-Improvement Mapping (Quick View)

- **Large model (RoBERTa 125M)** -> lightweight transformer backbone  
- **LIME explanation delay** -> intrinsic attention-based explanation  
- **High compute and memory overhead** -> compressed model + no perturbation-heavy XAI in real-time  
- **No privacy processing** -> regex-based sensitive data masking  
- **Text-only features** -> metadata + text embedding fusion  
- **No deployment metrics** -> add latency/throughput/overhead benchmarking  

---

## 8) Practical Execution Order

1. Implement and verify baseline first.
2. Freeze baseline results in `outputs/reports/baseline_results.md`.
3. Add one improvement at a time (ablation-style).
4. Evaluate after each change.
5. Build final improved pipeline and benchmark.
6. Write final comparison and conclusion.

This order will make your final thesis/report stronger because each improvement is measurable and directly linked to a baseline limitation.
>>>>>>> af1054e (Initial upload)
