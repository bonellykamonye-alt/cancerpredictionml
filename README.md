# 🩺 HealthPredict – Cancer Risk Prediction System

An interactive machine learning application that predicts cancer risk levels based on selected lifestyle and environmental factors.

HealthPredict combines a trained **Random Forest Classification model**, a **FastAPI backend**, and a responsive **HTML, CSS, and JavaScript frontend** to provide risk-level predictions through a simple user interface.

> ⚠️ **Disclaimer:** HealthPredict is an educational machine learning project. Its predictions are not medical diagnoses, clinically validated risk assessments, or substitutes for professional medical advice.

---

## 📌 Project Overview

Cancer risk can be influenced by multiple lifestyle and environmental factors. This project explores how machine learning can classify risk levels using selected input variables.

The application predicts one of three categories:

- 🟢 Low Risk
- 🟡 Medium Risk
- 🔴 High Risk

Users enter information into a web form, which is sent to a FastAPI backend. The backend loads the trained machine learning model, processes the input, and returns a predicted risk category alongside model-generated class scores.

---

## 🎯 Objectives

- Develop a machine learning classification model for cancer risk-level prediction.
- Apply data preprocessing and feature selection techniques.
- Train and evaluate a Random Forest classifier.
- Save and reuse a trained model with Joblib.
- Build a REST API using FastAPI.
- Develop an interactive frontend using HTML, CSS, and JavaScript.
- Integrate the frontend and backend.
- Explore deployment of a complete machine learning web application.

---

## 🧠 Machine Learning

### Model

**Random Forest Classifier**

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees to improve classification performance and reduce overfitting compared with a single decision tree.

### Target Variable

`Risk_Level`

Possible classes:

- Low
- Medium
- High

### Features

The model uses the following eight input features:

| Feature | Description |
|---|---|
| Age | User's age |
| Smoking | Smoking-related factor score |
| Alcohol_Use | Alcohol-use factor score |
| Obesity | Obesity-related factor score |
| Diet_Red_Meat | Red-meat consumption factor score |
| Diet_Salted_Processed | Salted and processed food factor score |
| Fruit_Veg_Intake | Fruit and vegetable intake factor score |
| Air_Pollution | Air pollution exposure factor score |

The input ranges are based on the dataset used to train the model and should not be interpreted as universal medical scales.

---

## 🛠️ Technologies Used

### Machine Learning
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

### Backend
- FastAPI
- Pydantic
- Uvicorn

### Frontend
- HTML5
- CSS3
- JavaScript
- Fetch API

### Development Tools
- Visual Studio Code
- Jupyter Notebook
- Git
- GitHub

---

 Project Structure

```text
HealthPredict/
│
├── main.py
├── regression.py
├── cancer.ipynb
├── cancer-risk-factors.csv
├── requirements.txt
├── README.md
│
├── models/
│   ├── risk_model_v1.joblib
│   ├── feature_columns.joblib
│   └── risk_model_v1.json
│
└── frontend/
    ├── index.html
    ├── style.css
    ├── script.js
    └── medical-bg.jpg
```

### File Descriptions

| File | Purpose |
|---|---|
| `main.py` | FastAPI application and prediction endpoints |
| `regression.py` | Model development and training workflow; despite the historical filename, the task is classification |
| `cancer.ipynb` | Exploratory data analysis and dataset investigation |
| `cancer-risk-factors.csv` | Dataset used for model development |
| `risk_model_v1.joblib` | Serialized trained classifier |
| `feature_columns.joblib` | Saved model input feature order |
| `risk_model_v1.json` | Model-related metadata |
| `index.html` | Frontend page structure |
| `style.css` | Frontend styling and responsive layout |
| `script.js` | Form handling and API communication |

---

## ⚙️ How It Works

1. The user opens the HealthPredict web interface.
2. The user enters the required risk-factor information.
3. JavaScript collects and validates the form data.
4. The frontend sends a JSON request to the FastAPI backend.
5. FastAPI validates the incoming data.
6. The trained Random Forest model generates a prediction.
7. The backend returns the predicted class and class scores.
8. The frontend displays the result to the user.

---

## 🚀 Running the Project Locally

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project directory:

```bash
cd HealthPredict
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Important:** Use compatible dependency versions matching the environment in which the saved model was trained. Scikit-learn model persistence is version-sensitive.

### 4. Start the Backend

```bash
uvicorn main:app --reload
```

The API should be available at:

```text
http://127.0.0.1:8000
```

### 5. Open API Documentation

FastAPI automatically provides interactive documentation:

```text
http://127.0.0.1:8000/docs
```

You can test the prediction endpoint directly from the documentation page.

### 6. Launch the Frontend

Open the `frontend` folder in Visual Studio Code.

Use the Live Server extension to launch:

```text
http://127.0.0.1:5500
```

Ensure that the backend is running before submitting predictions.

---

## 🔌 API Endpoints

### GET `/`

Returns a basic message confirming that the API is running.

### POST `/predict`

Accepts user risk-factor information and returns a predicted risk category and class scores.

#### Example Request

```json
{
  "Age": 68,
  "Smoking": 7,
  "Alcohol_Use": 2,
  "Obesity": 8,
  "Diet_Red_Meat": 5,
  "Diet_Salted_Processed": 3,
  "Fruit_Veg_Intake": 7,
  "Air_Pollution": 6
}
```

#### Example Response

```json
{
  "predicted_risk_level": "Medium",
  "class_probabilities": {
    "Low": 0.15,
    "Medium": 0.75,
    "High": 0.10
  }
}
```

*Example output only. Actual predictions depend on the trained model and submitted inputs.*

The returned class scores are model outputs and should not be interpreted as clinically calibrated probabilities of developing cancer.

---

## 📊 Model Evaluation

The project explores classification evaluation techniques such as:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

Because the risk categories may be imbalanced, accuracy alone is insufficient to evaluate the model.

Particular attention should be given to recall and F1-score for the Low and High classes.

---

## 🔐 Important Considerations

- The application is intended for educational and demonstration purposes.
- The model is trained on a particular dataset and may not generalize to real populations.
- Model predictions do not establish whether someone has cancer.
- The dataset's feature definitions and scoring ranges should be documented before real-world use.
- A real clinical system would require validated data, appropriate clinical oversight, external validation, privacy safeguards, and regulatory assessment.
- API deployment should use appropriate security, validation, and CORS configuration.

---

## 🔮 Future Improvements

- Deploy the application online.
- Improve model performance on minority classes.
- Compare Random Forest with other classification algorithms.
- Add model explainability using SHAP.
- Add stronger input validation and automated tests.
- Improve accessibility and mobile responsiveness.
- Add secure logging and monitoring.
- Explore model versioning and reproducible training.
- Investigate external validation using appropriate datasets.

---

## 👨‍💻 Author

**Bonelly Kamonye**

Business Information Technology Student  
Aspiring Data Scientist and AI/ML Engineer

GitHub: [bonellykamonye-alt](https://github.com/bonellykamonye-alt)

---

## 📄 License

Choose and add an appropriate open-source license before allowing others to reuse or redistribute this project.
