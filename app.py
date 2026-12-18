"""
Review Recommendation Predictor: demo app.

Paste a clothing review and the model predicts whether the customer would
recommend the product, and highlights which words drove that decision (LIME).

Run:  python train_model.py      (once, creates review_model.joblib)
      streamlit run app.py
"""
import os

import joblib
import pandas as pd
import streamlit as st
from lime.lime_text import LimeTextExplainer

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'review_model.joblib')

EXAMPLES = {
    'Happy customer': ('Love it!', 'This dress fits perfectly and the fabric is so soft. I got so many compliments, ordering it in another color.'),
    'Unhappy customer': ('Disappointed', 'The material is scratchy and it runs very small. It looked nothing like the picture so I am returning it.'),
    'Mixed feelings': ('Cute but', 'The color is beautiful but the fit is boxy and the fabric feels thin. Not sure I will keep it.'),
}

st.set_page_config(page_title='Review Recommendation Predictor', page_icon='🛍️', layout='centered')


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle['model'], bundle['threshold']


def predict(model, threshold, texts):
    p_not_rec = model.predict_proba(texts)[:, 0]
    return p_not_rec, p_not_rec >= threshold


st.title('🛍️ Review Recommendation Predictor')
st.write('Paste a customer review of a clothing item. The model predicts whether the customer would '
         '**recommend** the product and shows which words drove the decision.')

if not os.path.exists(MODEL_PATH):
    st.error('Model file not found. Run `python train_model.py` first, then reload this page.')
    st.stop()

model, threshold = load_model()

example = st.selectbox('Try an example, or write your own below:', ['(write my own)'] + list(EXAMPLES))
default_title, default_text = EXAMPLES.get(example, ('', ''))
title = st.text_input('Review title', value=default_title)
review = st.text_area('Review text', value=default_text, height=150)

if st.button('Predict', type='primary'):
    full_text = (title.strip() + '. ' + review.strip()).strip(' .')
    if not full_text:
        st.warning('Please enter a title or review text.')
        st.stop()

    p_not_rec, is_not_rec = predict(model, threshold, [full_text])
    p_not_rec, is_not_rec = float(p_not_rec[0]), bool(is_not_rec[0])

    if abs(p_not_rec - threshold) < 0.10:
        verdict = 'Leans NOT recommend' if is_not_rec else 'Leans recommend'
        st.warning(f'🤔 **Borderline: {verdict}**: {p_not_rec:.0%} likelihood of being unhappy, '
                   f'close to the {threshold:.0%} cut-off. The review has mixed signals.')
    elif is_not_rec:
        st.error(f'👎 **Would NOT recommend**: {p_not_rec:.0%} likelihood of being unhappy')
    else:
        st.success(f'👍 **Would recommend**: {1 - p_not_rec:.0%} likelihood of being happy')
    st.caption(f'Flagged as "not recommended" when the likelihood of being unhappy is {threshold:.0%} or more '
               '(cut-off tuned for the best balance between catching unhappy customers and false alarms).')

    with st.spinner('Explaining the prediction...'):
        explainer = LimeTextExplainer(class_names=['not recommended', 'recommended'])
        exp = explainer.explain_instance(full_text, model.predict_proba, num_features=8, num_samples=1000)
    words = pd.DataFrame(exp.as_list(), columns=['word', 'weight'])
    words['pushes towards'] = words['weight'].apply(lambda w: '👍 recommend' if w > 0 else '👎 not recommend')
    words['strength'] = words['weight'].abs().round(3)

    st.subheader('Why?')
    st.write('Words that pushed the prediction most (LIME explanation):')
    st.dataframe(words[['word', 'pushes towards', 'strength']], hide_index=True, width='stretch')
    st.bar_chart(words.set_index('word')['weight'], horizontal=True)
    st.caption('Positive weight → pushes towards "recommend"; negative → towards "not recommend".')

with st.expander('About this model'):
    st.markdown(
        '- **Data:** 23,486 women\'s clothing reviews from an e-commerce store, labelled by whether the customer recommends the item.\n'
        '- **Model:** TF-IDF on title + review text → SMOTE class balancing → Multinomial Naive Bayes, with a tuned decision cut-off.\n'
        '- **Test-set results:** 88% accuracy; catches 67% of unhappy customers, and 68% of the reviews it flags are truly unhappy.\n'
        '- See `README.md` for how it compares with Logistic Regression and Random Forest.'
    )
