import pandas as pd
import numpy as np
from collections import Counter

# visualisation
import matplotlib.pyplot as plt
import seaborn as sns

# NPL
from textblob import TextBlob
import nltk
from nltk.tokenize import word_tokenize
from nltk.util import ngrams
from nltk.corpus import stopwords 
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import classification_report, f1_score, recall_score, precision_score, accuracy_score
from sklearn.model_selection import cross_val_predict
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import shap
from lime import lime_text
from sklearn.pipeline import make_pipeline
from lime.lime_text import LimeTextExplainer

import warnings
warnings.filterwarnings("ignore")

# NLTK data needed for tokenizing, stopwords and lemmatizing (downloads once)
for _pkg in ['punkt', 'punkt_tab', 'stopwords', 'wordnet']:
    nltk.download(_pkg, quiet=True)


# Reading the data
df = pd.read_csv('Womens Clothing E-Commerce Reviews.csv')
df.head()

# Inspecting the variables
df.info()

# Drop the first column, which has the duplicate index information
df = df.drop(['Unnamed: 0'],axis=1)


# Fill the missing values with blank from the ‘Review Text’ column 
df['Review Text'].fillna('',inplace=True)

# Create new variables
# review length
df['Character Count']= df['Review Text'].apply(len)


# polarity
df['Polarity Score'] = df['Review Text'].apply(lambda x: TextBlob(x).sentiment.polarity)

# add sentiment columns
df['Sentiment']=''
df.loc[df['Polarity Score']>0,'Sentiment']='Positive'
df.loc[df['Polarity Score']==0,'Sentiment']='Neutral'
df.loc[df['Polarity Score']<0,'Sentiment']='Negative'

# text preprocessing
lemmatizer = WordNetLemmatizer()
_SW = set(stopwords.words('english'))
def remove_noise(text):
    # leave only the lovercase and alpha letters without stopwords
    tokens = [w for w in word_tokenize(text.lower()) if w.isalpha()]
    no_stops = [t for t in tokens if t not in _SW]
    lemmatized = [lemmatizer.lemmatize(t) for t in no_stops]
    return lemmatized

df['Filtered Review']=df['Review Text'].astype(str).apply(remove_noise)

df.head()

#Correlation Matrix for All Women Clothing Review Factors
plt.figure(figsize=[9,6])
_ = sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f",cbar_kws={'label': 'Correlation Coefficient'})
plt.title("Correlation Matrix for All Women Clothing Review Factors")
plt.xticks(rotation=45)
plt.show()

# overall age distribution
sns.set()
sns.histplot(df.Age, kde=True)
plt.xlabel('Age')
plt.ylabel('Density')
plt.title('Number of reviews per age')
plt.show()

# the relationship between Positive Feedback vs Age
sns.jointplot(x=df['Positive Feedback Count'],y=df.Age,kind='reg')
plt.show()


# the total number of clothing ID 
print('the total number of Clothing ID in this dataset is: '+str(len(df['Clothing ID'].value_counts())))

# the top 30 clothing ID
plt.figure(figsize=(12, 6))
df['Clothing ID'].value_counts()[:30].plot(kind='bar')
plt.xticks(rotation=45)
plt.xlabel('Clothing ID')
plt.ylabel('Count')
plt.title('Top 30 reviewed Clothing ID')
plt.show()

# find what is the most popular reivewing items
df1=df[df['Clothing ID'].isin([1078,863,1094])]['Class Name'].unique()
print('the most popular riewing items are : '+ str(df1))

# overal infro of the top reivewing items
df[df['Clothing ID'].isin([1078, 862,1094])].describe().drop('count',axis=0).drop('Clothing ID',axis =1)

# overall Rating and Recommended IND distribution
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
sns.countplot(x=df.Rating)
plt.title('Rating Distribution')
plt.subplot(1,2,2)
sns.countplot(x=df['Recommended IND'])
plt.title('Recommended IND Distribution')
plt.show()

# Numbers of Rating by Recimmended IND
plt.figure(figsize=[9,6])
sns.countplot(x="Rating", hue="Recommended IND",data=df)
plt.title('Numbers of Rating by Recimmended IND')
plt.ylabel("Count")
plt.show()

# The Not recommend Portion
dislike = df['Recommended IND'].value_counts()[0]/(df['Recommended IND'].value_counts()[0]+df['Recommended IND'].value_counts()[1])
print('The Not recommend Portion in this datset is : '+str(dislike))

plt.figure(figsize = ((8,6)))
recommended = df[df['Recommended IND'] ==1]
not_recommended = df[df['Recommended IND']==0]
sns.countplot(x=recommended['Department Name'], order=df["Department Name"].value_counts().index,alpha=0.8, label = 'Recommended')
sns.countplot(x=not_recommended['Department Name'],order = df["Department Name"].value_counts().index,color= 'green',label='Not recommended')
plt.xticks(rotation=45)
plt.legend(loc= 'upper right')
plt.title('Recommendation Distribution in Department Name')
plt.show()

plt.figure(figsize = ((16,9)))
sns.countplot(x=recommended['Class Name'], order=df["Class Name"].value_counts().index,alpha=0.8, label = 'Recommended')
sns.countplot(x=not_recommended['Class Name'],order = df["Class Name"].value_counts().index,color= 'green',label='Not recommended')
plt.xticks(rotation=45)
plt.legend(loc= 'upper right')
plt.title('Recommendation Distribution in Class Name')
plt.show()

# reviw length in rating
rating = df.groupby(['Rating'])['Character Count'].count()
rating

# review length distribution on Rating
df.groupby('Rating')['Character Count'].plot(kind = 'density',alpha=0.6)
plt.legend()
plt.xlabel('character count')
plt.title('character count distribution on Rating')
plt.show()

# review length distribution on Recommendation
df.groupby('Recommended IND')['Character Count'].plot(kind = 'hist',alpha = 0.6)
plt.legend()
plt.xlabel('character count')
plt.title('character count Distribution on Recommendation')
plt.show()

# sentiment analysis
df.groupby('Sentiment')['Polarity Score'].plot(kind = 'hist',alpha=0.5)
plt.legend()
plt.title('Polarity Distribution on Sentiment')
plt.xlabel('Polarity')
plt.show()

df['Filtered Review'] = df['Filtered Review'].apply(lambda x: ' '.join(x))

# initialize the vectorizer
count = CountVectorizer(stop_words='english',min_df=0.005,ngram_range=(1,2))
count.fit(df['Filtered Review'])
len(count.vocabulary_)

#transform the document into a bag of words
bag_of_words = count.transform(df['Filtered Review'])

# check the top 20 most common terms
occ = np.asarray(bag_of_words.sum(axis=0)).ravel().tolist()
counts_df = pd.DataFrame({'term': count.get_feature_names_out(), 'occurrences': occ})
count_top_20 = counts_df.sort_values(by='occurrences', ascending=False).head(20)

count_top_20.columns

# plot the top 20 most common terms
fig, axes= plt.subplots(nrows=1, ncols=1,figsize=(12,6))
count_top_20.plot(ax=axes,kind='bar',x='term')
plt.xticks(rotation=60)
plt.title('Top 20 Most Common Words')
plt.show()

# use the TfidfTransformer to calculate the weights for each term
transformer = TfidfTransformer()
transformed_weights = transformer.fit_transform(bag_of_words)

# check the top 20 most common terms by average ti-idf weight
weights = np.asarray(transformed_weights.mean(axis=0)).ravel().tolist()
weights_df = pd.DataFrame({'term': count.get_feature_names_out(), 'weight': weights})
weight_top_20= weights_df.sort_values(by='weight', ascending=False).head(20)

# plot the top 20 most common terms by average ti-idf weight
fig, axes= plt.subplots(nrows=1, ncols=1,figsize=(12,6))
weight_top_20.plot(ax=axes,kind='bar',x='term')
plt.xticks(rotation=60)
plt.title('Top 20 Most Common Words By Average ti-idf Weight')
plt.show()

# setup X,y value
# Combine the review Title (e.g. "Disappointed", "Love it!") with the review text: titles carry strong signal
df['Title'] = df['Title'].fillna('')
text = (df['Title'] + '. ' + df['Review Text']).str.strip(' .')
y = df['Recommended IND']

# train-test split the data and fit-transform the X value to ti-idf vectorizer
text_train, text_test, y_train, y_test = train_test_split(text, y, test_size=0.33, random_state=42)
vectorizer = TfidfVectorizer(stop_words='english',min_df=0.005,ngram_range=(1,2))
X_train = vectorizer.fit_transform(text_train)
X_test = vectorizer.transform(text_test)

# Balance the classes with SMOTE (only ~18% of reviews are "not recommended").
# SMOTE is applied to TRAINING data only; the test set stays untouched real data.
X_train_bal, y_train_bal = SMOTE(random_state=42).fit_resample(X_train, y_train)
print('class counts before SMOTE:', dict(Counter(y_train)), ' after SMOTE:', dict(Counter(y_train_bal)))


def smote_grid(model, grid):
    """Grid search with SMOTE inside each CV fold, so synthetic samples never leak into validation folds."""
    pipe = ImbPipeline([('smote', SMOTE(random_state=42)), ('clf', model)])
    # macro F1 rewards getting BOTH classes right, instead of favouring the majority "recommended" class
    return GridSearchCV(pipe, {'clf__' + k: v for k, v in grid.items()}, scoring="f1_macro", cv=5)


def best_params(search):
    return {k.replace('clf__', ''): v for k, v in search.best_params_.items()}


def tune_threshold(model):
    """Pick the probability cut-off for "not recommended" (class 0) that maximises macro F1,
    using out-of-fold predictions on the TRAINING data (SMOTE inside each fold), so the test set stays unseen."""
    pipe = ImbPipeline([('smote', SMOTE(random_state=42)), ('clf', clone(model))])
    p_not_rec = cross_val_predict(pipe, X_train, y_train, cv=5, method='predict_proba')[:, 0]
    thresholds = np.round(np.arange(0.20, 0.81, 0.05), 2)
    scores = [f1_score(y_train, np.where(p_not_rec >= t, 0, 1), average='macro') for t in thresholds]
    best_t = float(thresholds[int(np.argmax(scores))])
    print('threshold tuning (train out-of-fold macro F1):', dict(zip(thresholds.tolist(), np.round(scores, 3).tolist())))
    print('chosen threshold for "not recommended":', best_t)
    return best_t


def predict_at(model, X, threshold):
    return np.where(model.predict_proba(X)[:, 0] >= threshold, 0, 1)


results = []


def evaluate(name, model, threshold):
    """Print the test-set report at the default 0.5 cut-off and at the tuned cut-off, and keep a summary row."""
    for label, t in (('default 0.50', 0.5), ('tuned %.2f' % threshold, threshold)):
        pred = predict_at(model, X_test, t)
        print('\n=== %s, threshold %s ===' % (name, label))
        print(classification_report(y_test, pred))
        results.append({'model': name, 'threshold': label,
                        'accuracy': accuracy_score(y_test, pred),
                        'not_rec_recall': recall_score(y_test, pred, pos_label=0),
                        'not_rec_precision': precision_score(y_test, pred, pos_label=0),
                        'not_rec_f1': f1_score(y_test, pred, pos_label=0),
                        'macro_f1': f1_score(y_test, pred, average='macro')})
    ConfusionMatrixDisplay.from_predictions(y_test, predict_at(model, X_test, threshold), normalize='true')
    plt.title('%s (threshold %.2f)' % (name, threshold))
    plt.show()


# GridSearch
naive_gird = {'alpha':[.1, 1, 5, 10, 50]}
classifier = smote_grid(MultinomialNB(), naive_gird)
classifier.fit(X_train, y_train)
print('best parameter:{}'.format(best_params(classifier)),'best score: {}'.format(classifier.best_score_))

# fit the data with best model
classifier = MultinomialNB(**best_params(classifier))
classifier.fit(X_train_bal, y_train_bal)
nb_threshold = tune_threshold(classifier)
evaluate('Naive Bayes', classifier, nb_threshold)

# GirdSearch
logreg_gird = {'C':[.1, 1, 5, 10]}
logreg = smote_grid(LogisticRegression(max_iter=1000), logreg_gird)
logreg.fit(X_train, y_train)
print('best parameter:{}'.format(best_params(logreg)),'best score:{}'.format(logreg.best_score_))

# fit the data with best model
logreg = LogisticRegression(**best_params(logreg), max_iter=1000)
logreg.fit(X_train_bal, y_train_bal)
lr_threshold = tune_threshold(logreg)
evaluate('Logistic Regression', logreg, lr_threshold)

#GirdSearch
random_gird={'max_depth':[10,30,50,70],
             'min_samples_leaf':[1,2,4,6],
              'max_features':['sqrt','log2']}
model_rf = smote_grid(RandomForestClassifier(), random_gird)

model_rf.fit(X_train, y_train)
print('best parameter:{}'.format(best_params(model_rf)),'best score:{}'.format(model_rf.best_score_))

# # fit the data with best model
model_rf = RandomForestClassifier(**best_params(model_rf), n_estimators=500)
model_rf.fit(X_train_bal,y_train_bal)
rf_threshold = tune_threshold(clone(model_rf).set_params(n_estimators=100))  # 100 trees for tuning speed
evaluate('Random Forest', model_rf, rf_threshold)

# Summary of all models on the test set
summary = pd.DataFrame(results)
print('\n=== SUMMARY (test set) ===')
print(summary.round(3).to_string(index=False))

# load JS visualization code to notebook


# explain the model's predictions using SHAP values
explainer = shap.LinearExplainer(logreg,X_train)
shap_values = explainer.shap_values(X_test)

# put all the features in a dataframe
new_df = pd.DataFrame(X_test.toarray(),columns = vectorizer.get_feature_names_out())

# summarize the effects of all the features
shap.summary_plot(shap_values,new_df)

# make a pipeline for vectorizer and logistic regression classifier
pipeline = make_pipeline(vectorizer,logreg)

# explain the model's predictions using LIME values
lime_explainer = LimeTextExplainer(bow=False,class_names=[0,1])
for idx in(14,41,56,58,61,67,78,103,107,121,125,141,142,148):
    exp = lime_explainer.explain_instance(text_test.iloc[idx], pipeline.predict_proba, num_features=8)
    print('True class: %s' % y_test.iloc[idx])
    print(exp.as_list())
    exp.save_to_file('lime_explanation_%d.html' % idx)


