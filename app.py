import pickle
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download NLTK resources (needed for Streamlit Cloud)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# Initialize
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Load vectorizer
with open('vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

# Load model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)


# Text preprocessing
def transform_text(text):

    # Lowercase
    text = text.lower()

    # Tokenize
    words = nltk.word_tokenize(text)

    # Remove special characters
    words = [word for word in words if word.isalnum()]

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    # Stemming
    words = [ps.stem(word) for word in words]

    return " ".join(words)


# ---------------- UI ---------------- #

st.set_page_config(page_title="Spam Classifier", page_icon="📩")

st.title("📩 Email / SMS Spam Classifier")

st.write("Enter a message below to check whether it is **Spam** or **Not Spam**.")

input_sms = st.text_area("✉️ Enter your message")

# Predict button
if st.button("Predict"):

    if input_sms.strip() == "":
        st.warning("⚠️ Please enter a message first")

    else:

        # Preprocess text
        transformed_sms = transform_text(input_sms)

        # Vectorize
        vector_input = tfidf.transform([transformed_sms]).toarray()

        # Predict
        prediction = model.predict(vector_input)[0]

        st.subheader("Result:")

        if prediction == 1:
            st.error("🚨 This message is **Spam**")
        else:
            st.success("✅ This message is **Not Spam**")