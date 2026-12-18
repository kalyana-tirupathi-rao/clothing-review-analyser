# Customer Feedback Analyser: Women's Clothing Reviews

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://clothing-review-analyser.streamlit.app/)

**▶ Live demo: [clothing-review-analyser.streamlit.app](https://clothing-review-analyser.streamlit.app/)**. Paste a review and see the prediction and the words behind it.

Predict from a customer's review whether they would **recommend** the product, and explain *why*.
The focus is on catching **unhappy customers**, so that a business can follow up with them and find problem products.

> *"Disappointed. The material is scratchy and it runs very small, returning it."* → 👎 **Would NOT recommend** (88%)
> *"Love it! Fits perfectly and the fabric is so soft, got so many compliments."* → 👍 **Would recommend** (81%)

## Why it matters
An online store receives thousands of reviews and nobody can read them all. This model:
- **flags unhappy customers automatically**, so they can be contacted before they churn;
- **shows which words drive dissatisfaction** (e.g. *scratchy*, *runs small*, *boxy*, *returning*), pointing to product problems;
- handles the **imbalance** in the data: only ~18% of reviews are negative, so a naive model can score well just by saying "recommended" every time.

## Dataset
`Womens Clothing E-Commerce Reviews.csv`: 23,486 reviews with title, review text, rating, age, department and
`Recommended IND` (1 = recommends, 0 = does not), the target.

## Approach
1. **Exploratory analysis:** ratings, ages, departments, most-reviewed items, most common words.
2. **Text features:** TF-IDF (single words and word pairs) on **review title + review text**.
3. **Class balancing:** **SMOTE** creates synthetic negative examples in the training data only (inside each cross-validation fold, so nothing leaks into validation or test data).
4. **Models:** Multinomial Naive Bayes, Logistic Regression and Random Forest, each tuned by grid search on **macro F1**.
5. **Decision cut-off tuning:** the probability at which a review is called "not recommended" is tuned on out-of-fold *training* predictions.
6. **Explainability:** **SHAP** for global word importance and **LIME** for individual predictions.

All results below are on a held-out **test set of 7,751 reviews** the models never saw during training or tuning.

## Results

**Final models** (scores for "not recommended" reviews):

| Model | Cut-off | Unhappy customers caught (recall) | Flagged reviews truly unhappy (precision) | F1 | Overall accuracy |
|---|---|---|---|---|---|
| **Naive Bayes** ✅ | 0.55 | 67% | **68%** | **0.68** | **88.4%** |
| Logistic Regression | 0.50 | **78%** | 59% | 0.67 | 86.3% |
| Random Forest* | 0.40–0.45 | 66–70% | 63% | 0.64–0.66 | 86.9–87.2% |

\* Random Forest results vary slightly between runs because its trees are randomised; the range covers two full runs.

**How each improvement helped** (best model's F1 for unhappy customers):

| Version | Change | F1 (unhappy) | Accuracy |
|---|---|---|---|
| Baseline | Original script, repaired to run on current libraries | 0.59 | 88% |
| + SMOTE | Balanced training classes | 0.63 | 84% |
| **Final** | + macro-F1 tuning, cut-off tuning, review titles | **0.68** | **88%** |

Baseline per model: Naive Bayes caught only 26% of unhappy customers, Logistic Regression 47%, Random Forest 34%.
They scored high accuracy mostly by predicting "recommended".

**Takeaways**
- **Naive Bayes (cut-off 0.55)** gives the best balance: it catches 2 in 3 unhappy customers, and 2 in 3 of the reviews it flags are truly unhappy.
- **Logistic Regression** catches the most unhappy customers (78%). Prefer it if missing an unhappy customer costs more than a wasted follow-up.
- Adding **review titles** helped every model; titles like "Disappointed" or "Returned it" are strong signals.

## Project files

| File | What it is |
|---|---|
| `Clothing_Review_Analysis.ipynb` | **Start here.** Full analysis with charts, results and explanations |
| `cloth.py` | The same analysis as a plain script |
| `train_model.py` | Trains the final model (about 1 minute) and saves `review_model.joblib` |
| `app.py` | Demo web app: paste a review, get a prediction and the words behind it |
| `lime_explanation_*.html` | Saved LIME explanations for 14 test reviews (open in a browser) |
| `previous_versions/` | Earlier versions (original, without SMOTE, SMOTE only) for comparison |

## How to run

```bash
pip install -r requirements.txt

# Demo app (opens in your browser)
streamlit run app.py

# Full analysis (about 20 minutes, mostly the Random Forest grid search)
pip install jupyter
jupyter notebook Clothing_Review_Analysis.ipynb      # or: python cloth.py

# Optional: retrain and re-save the demo's model (about 1 minute)
python train_model.py
```

## Possible next steps
- Fine-tune a transformer model (e.g. DistilBERT), which usually beats TF-IDF models on review sentiment.
- Combine with other columns (rating, department) or predict the 1–5 star rating.
- Track problem words per product to produce a "top complaints" report for each item.
