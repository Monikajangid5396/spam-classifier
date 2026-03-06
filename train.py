import pandas as pd
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# download nltk data
nltk.download('punkt')
nltk.download('stopwords')

# load dataset
df = pd.read_csv("spam.csv", encoding="latin1")

# drop unnecessary columns
df = df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'])

# rename columns
df.rename(columns={'v1': 'target', 'v2': 'text'}, inplace=True)

# convert ham/spam to 0/1
df['target'] = df['target'].map({'ham': 0, 'spam': 1})

# remove duplicates
df = df.drop_duplicates(keep='first')

# preprocessing tools
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# text cleaning function
def transform_text(text):
    text = text.lower()
    words = nltk.word_tokenize(text)
    words = [word for word in words if word.isalnum()]
    words = [word for word in words if word not in stop_words]
    words = [ps.stem(word) for word in words]
    return " ".join(words)

# apply preprocessing
df['transformed_text'] = df['text'].apply(transform_text)

# create corpus
corpus = df['transformed_text']

# target variable
y = df['target']

# TF-IDF
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(corpus)

# model
model = MultinomialNB()
model.fit(X, y)

# save model
pickle.dump(model, open('model.pkl', 'wb'))

# save vectorizer
pickle.dump(tfidf, open('vectorizer.pkl', 'wb'))

print("Model and Vectorizer saved successfully!")