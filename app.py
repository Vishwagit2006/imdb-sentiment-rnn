from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("imdb_rnn_model.h5", compile=False)

vocab_size = 10000
max_len = 200
# Load IMDB word index
word_index = imdb.get_word_index()
@app.route("/home")
def home():
    return "Hello World"

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    rating = None
    user_text = ""

    if request.method == "POST":
        user_text = request.form["text"]

        # Encode user text
        tokens = user_text.lower().split()
        encoded = []
        print(tokens)
        for word in tokens:
            if word in word_index and word_index[word] < vocab_size:
                encoded.append(word_index[word] + 3)
            else:
                encoded.append(2)  # unknown word

        padded = pad_sequences([encoded], maxlen=max_len)

        pred = model.predict(padded, verbose=0)[0][0]

        result = "Positive 😊" if pred > 0.5 else "Negative 😞"
        confidence = round(float(pred) * 100, 2)
        rating = round(float(pred) * 5, 2)

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        rating=rating,
        text=user_text
    )

if __name__ == "__main__":
    app.run(debug=True)
