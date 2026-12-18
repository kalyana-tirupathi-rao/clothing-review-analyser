"""
Train the final review classifier and save it for the demo app.

Model: TF-IDF (title + review text) -> SMOTE -> Multinomial Naive Bayes,
with a tuned probability cut-off for "not recommended".
This was the best model in cloth.py (see README.md). Takes about a minute.

Run:  python train_model.py
Output: review_model.joblib
"""
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB

RANDOM_STATE = 42

# ---- data: title + review text, label = Recommended IND (1 = recommends, 0 = does not) ----
df = pd.read_csv('Womens Clothing E-Commerce Reviews.csv')
text = (df['Title'].fillna('') + '. ' + df['Review Text'].fillna('')).str.strip(' .')
y = df['Recommended IND']
text_train, text_test, y_train, y_test = train_test_split(text, y, test_size=0.33, random_state=RANDOM_STATE)

# ---- pipeline: SMOTE runs only while training, never when predicting ----
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', min_df=0.005, ngram_range=(1, 2))),
    ('smote', SMOTE(random_state=RANDOM_STATE)),
    ('clf', MultinomialNB()),
])

# ---- pick the smoothing strength by macro F1 (rewards getting both classes right) ----
search = GridSearchCV(pipeline, {'clf__alpha': [0.1, 1, 5, 10, 50]}, scoring='f1_macro', cv=5)
search.fit(text_train, y_train)
model = search.best_estimator_
print('best alpha:', search.best_params_['clf__alpha'])

# ---- tune the "not recommended" cut-off on out-of-fold training predictions (test set stays unseen) ----
p_not_rec = cross_val_predict(model, text_train, y_train, cv=5, method='predict_proba')[:, 0]
thresholds = np.round(np.arange(0.20, 0.81, 0.05), 2)
scores = [f1_score(y_train, np.where(p_not_rec >= t, 0, 1), average='macro') for t in thresholds]
threshold = float(thresholds[int(np.argmax(scores))])
print('chosen threshold for "not recommended":', threshold)

# ---- final check on the held-out test set ----
pred = np.where(model.predict_proba(text_test)[:, 0] >= threshold, 0, 1)
print(classification_report(y_test, pred, target_names=['not recommended (0)', 'recommended (1)']))

joblib.dump({'model': model, 'threshold': threshold}, 'review_model.joblib')
print('saved review_model.joblib')
