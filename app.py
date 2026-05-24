import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# --- LOAD ASSETS ---
# Loading the files you created in your screenshots
model = pickle.load(open('trained_model.sav', 'rb'))
vectorizer = pickle.load(open('vectorizer.sav', 'rb'))
port_stem = PorterStemmer()

def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_content = stemmed_content.lower().split()
    stemmed_content = [port_stem.stem(word) for word in stemmed_content if not word in stopwords.words('english')]
    return ' '.join(stemmed_content)

# --- UI LAYOUT ---
st.set_page_config(page_title="Sentiment AI", page_icon="📊")

st.title("🐦 Twitter Sentiment Analysis")
st.markdown("Enter a tweet below to see if the model classifies it as **Positive** or **Negative**.")

# User Input
tweet = st.text_area("Tweet Input", placeholder="Type something like 'I am having a great day!'")

if st.button("Analyze"):
    if tweet:
        # 1. Preprocess
        processed_tweet = stemming(tweet)
        
        # 2. Vectorize
        input_data = vectorizer.transform([processed_tweet])
        
        # 3. Predict
        prediction = model.predict(input_data)
        
        # 4. Display Result
        st.divider()
        if prediction[0] == 0:
            st.error("### Result: Negative Sentiment 😟")
        else:
            st.success("### Result: Positive Sentiment 😊")
            
        # UI/UX Extra: The Inspection Panel
        with st.expander("View Preprocessing Details"):
            st.write(f"**Original:** {tweet}")
            st.write(f"**Stemmed Version:** `{processed_tweet}`")
    else:
        st.warning("Please enter some text first!")