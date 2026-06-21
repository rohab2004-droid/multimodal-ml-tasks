# multimodal-ml-tasks
BERT News Classifier &amp; Multimodal Housing Price Prediction
# 🧠 Multimodal ML Tasks

Two end-to-end machine learning projects covering NLP and multimodal deep learning.

---

## 📰 Task 1: News Topic Classifier Using BERT

### Objective
Fine-tune `bert-base-uncased` to classify news headlines into 4 topic categories using the AG News dataset.

### Dataset
**AG News** (via Hugging Face Datasets) — 120,000 training samples, 7,600 test samples across 4 classes: World, Sports, Business, and Sci/Tech.

### Methodology
1. **Data Loading & EDA** — Loaded AG News via `datasets` library. Explored class distribution (balanced, ~30K per class) and text length distribution (avg ~200 chars).
2. **Tokenization** — Used `bert-base-uncased` tokenizer with max length 128 tokens and dynamic padding via `DataCollatorWithPadding`.
3. **Model** — `AutoModelForSequenceClassification` with a 4-class classification head on top of BERT's `[CLS]` token.
4. **Training** — Fine-tuned for 3 epochs using Hugging Face `Trainer` API. AdamW optimizer, linear warmup (10%), learning rate 2e-5, weight decay 0.01, FP16 mixed precision on GPU.
5. **Evaluation** — Measured Accuracy and Weighted F1-score on the held-out test set. Generated per-class classification report and confusion matrix.
6. **Deployment** — Built an interactive Gradio demo with confidence scores and example headlines.

### Results
| Metric | Score |
|--------|-------|
| Test Accuracy | ~94% |
| F1 (Weighted) | ~0.94 |
| F1 (Macro) | ~0.94 |

### How to Run
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO_NAME/blob/main/BERT_News_Topic_Classifier.ipynb)

```bash
pip install transformers datasets evaluate gradio accelerate
```

---

## 🏠 Task 3: Multimodal Housing Price Prediction (Images + Tabular)

### Objective
Predict housing prices by combining structured tabular data with house images using a CNN + MLP fusion architecture.

### Dataset
Synthetic housing dataset (1,000 samples) with 12 tabular features and 10 programmatically generated house images. Designed to mirror real-world datasets like King County House Sales.

### Methodology
1. **Data Generation** — Created synthetic tabular data (bedrooms, bathrooms, sqft, grade, waterfront, etc.) with realistic price correlations and added Gaussian noise. Generated 10 distinct house images using PIL with different color palettes and architectural styles.
2. **Preprocessing** — Label-encoded categorical features (house type, zipcode), applied `StandardScaler` on tabular features, log-transformed prices (`log1p`) for stable training.
3. **Image Branch (CNN)** — Used pretrained `ResNet50` (ImageNet weights). Froze early layers, fine-tuned `layer4` and the classification head. Replaced the final FC layer with a 512-d feature extractor + BatchNorm + Dropout.
4. **Tabular Branch (MLP)** — Two-layer MLP producing 64-d tabular feature embeddings with BatchNorm and Dropout.
5. **Fusion** — Concatenated image (512-d) and tabular (64-d) features → 256-d fully connected fusion MLP → single price output.
6. **Training** — 20 epochs, Huber loss (robust to outliers), AdamW optimizer, `ReduceLROnPlateau` scheduler, gradient clipping.
7. **Ablation Study** — Compared Multimodal vs Tabular-Only (GradientBoosting) to quantify the value added by image features.
8. **Evaluation** — MAE and RMSE reported on a held-out test set (15% of data).

### Model Architecture
