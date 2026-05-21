from flask import Flask, render_template, request
import pickle
import PyPDF2
# load model and vectorizer
model = pickle.load(open('resume_model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

app = Flask(__name__)
skills_list = [
    "Python",
    "Java",
    "SQL",
    "Machine Learning",
    "Flask",
    "TensorFlow",
    "MongoDB",
    "NumPy",
    "Pandas",
    "OpenCV",
    "MySQL",
    "Linux",
    "Git",
    "HTML",
    "CSS"
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    file=request.files['resume_file']

    text=""
    if file:
        pdf_reader=PyPDF2.PdfReader(file)

        for page in pdf_reader.pages:
            text+=page.extract_text()
            found_skills=[]
            for skill in skills_list:
                if skill.lower() in text.lower():
                   found_skills.append(skill)

        data=vectorizer.transform([text])
        probs=model.predict_proba(data)[0]
        classes=model.classes_

        top3_idx=probs.argsort()[-3:][::-1]

        results =[]

        for i in top3_idx:
            results.append((classes[i],round(probs[i]*100,2)))
        return render_template('index.html',results=results,skills=found_skills)
            
    return render_template('index.html')        
   
if __name__ == "__main__":
    app.run(debug=True)