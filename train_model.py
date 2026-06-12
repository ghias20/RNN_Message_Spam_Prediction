import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense

# Load data
df = pd.read_csv("data/spam.csv", encoding="latin-1")

df = df[['v1','v2']]
df.columns = ['label','message']

# Encode labels
df['label'] = df['label'].map({
    'ham':0,
    'spam':1
})

X = df['message']
y = df['label']

# Tokenization
max_words = 10000
max_len = 100

tokenizer = Tokenizer(num_words=max_words)

tokenizer.fit_on_texts(X)

X_seq = tokenizer.texts_to_sequences(X)

X_pad = pad_sequences(
    X_seq,
    maxlen=max_len
)

# Save tokenizer
with open("tokenizer.pkl","wb") as f:
    pickle.dump(tokenizer,f)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_pad,
    y,
    test_size=0.2,
    random_state=42
)

# RNN Model
model = Sequential()

model.add(
    Embedding(
        input_dim=max_words,
        output_dim=64
    )
)

model.add(
    SimpleRNN(64)
)

model.add(
    Dense(
        1,
        activation='sigmoid'
    )
)

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2
)

loss, acc = model.evaluate(X_test,y_test)

print("Accuracy:",acc)

model.save("rnn_spam_model.keras")