# What are patients really saying? Sentiment analysis of 215,000 drug reviews

> Compared 8 deep learning models to automatically sort patient reviews into positive, neutral and negative. The best model (fine-tuned BERT) labels reviews with **86% accuracy**, turning thousands of free-text reviews into numbers a team can track.

![Model comparison](reports/figures/model_comparison.png)

## The problem
Pharma companies, healthcare platforms and review sites receive far more written feedback than anyone can read. Star ratings alone miss *why* people are unhappy. This project asks: **how well can AI read a patient review and tell whether the experience was positive, neutral or negative, and which model gives the best value for the cost?**

The same approach works for any business with text feedback: product reviews, support tickets, survey comments, app store reviews.

## The data
- **Source:** [UCI Drug Review Dataset (Drugs.com)](https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com) / [Kaggle](https://www.kaggle.com/datasets/jessicali9530/kuc-hackathon-winter-2018)
- **Size:** 215,063 reviews, each with drug name, condition, review text and a 1–10 rating
- **Labels:** rating 1–4 → negative, 5–6 → neutral, 7–10 → positive
- **Split used:** 60,000 train / 5,000 validation / 20,000 test (66% positive, 25% negative, 9% neutral)

## Approach
1. **Clean and split** the reviews (HTML decoding, de-duplication, stratified split).
2. **Build models from scratch:** BiLSTM, BiGRU and a hand-written Transformer encoder.
3. **Fine-tune pre-trained language models** with identical settings for a fair comparison: DistilBERT, BERT, RoBERTa, GPT-2.
4. **Test a cheaper training method (LoRA)** that trains under 1% of the model's weights.
5. **Compare on what matters to a client:** accuracy, macro-F1 (fairness across all three classes), training time, prediction speed and model size.

## Results
| Model | Accuracy | Macro-F1 | Train time (min) | Predict 20k reviews (s) | Params (M) |
|---|---|---|---|---|---|
| **BERT-base** | 0.862 | **0.706** | 18.0 | 57.5 | 109 |
| RoBERTa-base | **0.864** | 0.692 | 17.8 | 53.9 | 125 |
| DistilBERT | 0.856 | 0.688 | **9.1** | 28.7 | 67 |
| GPT-2 | 0.851 | 0.653 | 26.5 | 91.0 | 124 |
| RoBERTa + LoRA | 0.855 | 0.642 | 14.7 | 59.3 | 0.9 trainable |
| BiLSTM (scratch) | 0.820 | 0.606 | 3.4 | **1.0** | 4 |
| BiGRU (scratch) | 0.823 | 0.606 | 3.2 | 1.0 | 4 |
| Transformer (scratch) | 0.782 | 0.543 | 2.3 | 2.7 | 4 |

![Confusion matrices](reports/figures/confusion_matrices.png)

## Key findings
- **Pre-trained models win clearly:** fine-tuned BERT beats the best from-scratch model by about 10 points of macro-F1.
- **DistilBERT is the best value:** 97% of BERT's quality at half the training time and twice the prediction speed. This is what I'd recommend for a production system on a budget.
- **Negative and positive reviews are easy (86–95% recall); neutral ones are hard (under 30%).** Mixed reviews ("helped a little but made me sleepy") are genuinely ambiguous, so a business should treat "neutral" as a flag for human review.
- **LoRA** cuts trainable weights by over 99% with only a small accuracy loss, which is useful when many custom models are needed.

## What this means for a business
- Automatically tag every incoming review and track the share of negative feedback per product, week or region.
- Send negative and neutral reviews to the right team first.
- Use DistilBERT for speed and cost; use BERT when every point of accuracy matters.

## Tools
Python · PyTorch · Hugging Face Transformers · PEFT (LoRA) · scikit-learn · pandas · matplotlib · Google Colab (T4 GPU)

## How to run
1. Open [`notebooks/drug_review_sentiment.ipynb`](notebooks/drug_review_sentiment.ipynb) in Google Colab with a GPU runtime.
2. Download the dataset from Kaggle (link above) and upload `drugsComTrain_raw.csv` and `drugsComTest_raw.csv`.
3. Run all cells (about 2 hours on a free T4 GPU for all models).

## Contact
**Sivam Nachiappan** · [LinkedIn](https://www.linkedin.com/in/sivamnachiappan/) · sivamn256@gmail.com
