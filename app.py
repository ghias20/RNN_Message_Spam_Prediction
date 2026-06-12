import streamlit as st
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model
model = load_model("rnn_spam_model.keras")

with open("tokenizer.pkl","rb") as f:
    tokenizer = pickle.load(f)

max_len = 100

st.title("SMS Spam Detection")

sms = st.text_area(
    "Enter SMS Message"
)

if st.button("Predict"):

    seq = tokenizer.texts_to_sequences([sms])

    padded = pad_sequences(
        seq,
        maxlen=max_len
    )

    prediction = model.predict(padded)

    score = prediction[0][0]

    st.write(
        f"Spam Probability: {score:.4f}"
    )

    if score > 0.5:
        st.error("🚨 SPAM MESSAGE")
    else:
        st.success("✅ NOT SPAM")