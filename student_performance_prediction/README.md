# Student Performance Prediction System

A small individual full-stack machine-learning project built with Python, Flask, Pandas, Scikit-learn, Joblib, HTML/CSS and SQLite.

## Features

1. **User interface:** responsive student form and result pages using Flask/Jinja2 templates.
2. **Student data input:** accepts study hours, attendance, previous exam marks and assignment completion; validates the ranges.
3. **Data preprocessing:** loads the CSV with Pandas, converts numeric fields, removes missing/invalid rows and selects features/labels.
4. **Machine-learning model:** trains either a Decision Tree or K-Nearest Neighbors (KNN) classifier; reports test accuracy and a confusion matrix; saves the model with Joblib.
5. **Flask prediction:** loads the trained model and predicts Good, Average or Poor.
6. **Prediction history:** saves inputs and results in a local SQLite database and displays the latest 100 records, with a detail page for each record.

## Requirements

- Python 3.10 or newer recommended
- pip

## Run on Windows

Open Command Prompt or the VS Code terminal in this project folder.

```bash
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
py train_model.py
py app.py
```

Open the local address printed by Flask (normally `http://127.0.0.1:5000`).

## Run on macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_model.py
python app.py
```

## Choose the classifier

The default is a Decision Tree. To train a KNN model instead:

**Windows Command Prompt:**
```bat
set MODEL_TYPE=knn
py train_model.py
py app.py
```

**macOS/Linux:**
```bash
MODEL_TYPE=knn python train_model.py
python app.py
```

Accepted values are `decision_tree` and `knn`. The KNN implementation includes feature standardisation because KNN is distance-based.

## Dataset format

Replace `data/student_performance.csv` with a real, appropriately permissioned dataset using these exact column names:

```text
study_hours,attendance_percentage,previous_exam_marks,assignment_completion,performance_category
```

`performance_category` must contain `Good`, `Average` or `Poor`. The training script removes rows with missing values and invalid categories. It uses an 80/20 train/test split with a fixed random seed.

**Important dataset limitation:** The CSV included in this project is synthetic demonstration data generated for testing the application. It is not real student data and cannot establish that the model predicts actual academic performance. Any accuracy reported from it is not evidence of real-world validity. Replace it with a suitable real dataset and evaluate it before drawing conclusions.

## Project structure

```text
student_performance_prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── student_performance.csv
├── models/                 # trained model and metrics are created here
├── static/
│   └── style.css
└── templates/
    ├── base.html
    ├── index.html
    ├── result.html
    ├── history.html
    └── detail.html
```

The SQLite database (`prediction_history.db`) is created automatically when the Flask application starts. The trained model is saved in `models/` when `train_model.py` runs or when the app first needs a missing model.

## Notes

- This is a local educational project, not a production deployment.
- Change `SECRET_KEY` in `app.py` before deploying anywhere beyond local development.
- Flask's debug mode is enabled only for local development; turn it off for deployment.
- SQLite was selected for prediction history because the assignment allows SQLite or MongoDB. MongoDB is not required to run this version.
- Do not enter identifiable student information into a public deployment without appropriate consent, security and data-protection safeguards.
