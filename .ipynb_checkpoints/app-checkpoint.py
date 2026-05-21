from flask import Flask, render_template, request
import pickle

# load model and vectorizer
model = pickle.load(open('resume_model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        resume = request.form['resume']
        data = vectorizer.transform([resume])

        probs = model.predict_proba(data)[0]
        classes = model.classes_

        # get top 3
        top3_idx = probs.argsort()[-3:][::-1]

        results = []
        for i in top3_idx:
            results.append((classes[i], round(probs[i]*100, 2)))

        return render_template(
            'index.html',
            results=results
        )

if __name__ == "__main__":
    app.run(debug=True)