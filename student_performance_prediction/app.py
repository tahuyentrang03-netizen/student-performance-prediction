"""Flask web application for student performance prediction."""
from datetime import datetime
from pathlib import Path
import sqlite3
import os

import joblib
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "prediction_history.db"
MODEL_PATH = BASE_DIR / "models" / "student_performance_model.joblib"
FEATURES = ["study_hours", "attendance_percentage", "previous_exam_marks", "assignment_completion"]

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "development-only-change-me")


def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialise_database():
    with get_db_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                study_hours REAL NOT NULL,
                attendance_percentage REAL NOT NULL,
                previous_exam_marks REAL NOT NULL,
                assignment_completion REAL NOT NULL,
                predicted_category TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def load_model():
    if not MODEL_PATH.exists():
        from train_model import train_model
        train_model()
    saved = joblib.load(MODEL_PATH)
    return saved["model"]


def validate_student_data(form):
    fields = {
        "study_hours": ("Study hours per day", 0, 24),
        "attendance_percentage": ("Attendance percentage", 0, 100),
        "previous_exam_marks": ("Previous exam marks", 0, 100),
        "assignment_completion": ("Assignment completion", 0, 100),
    }
    values = {}
    errors = []
    for key, (label, minimum, maximum) in fields.items():
        raw_value = form.get(key, "").strip()
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a number.")
            continue
        if not minimum <= value <= maximum:
            errors.append(f"{label} must be between {minimum} and {maximum}.")
        values[key] = value
    return values, errors


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    values, errors = validate_student_data(request.form)
    if errors:
        for error in errors:
            flash(error, "error")
        return render_template("index.html", form_data=request.form), 400

    input_data = pd.DataFrame([[values[column] for column in FEATURES]], columns=FEATURES)
    prediction = str(load_model().predict(input_data)[0])

    with get_db_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO predictions (
                study_hours, attendance_percentage, previous_exam_marks,
                assignment_completion, predicted_category, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, (
            values["study_hours"], values["attendance_percentage"],
            values["previous_exam_marks"], values["assignment_completion"],
            prediction, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
        prediction_id = cursor.lastrowid

    return render_template("result.html", prediction=prediction, values=values, prediction_id=prediction_id)


@app.route("/history")
def history():
    with get_db_connection() as connection:
        records = connection.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT 100"
        ).fetchall()
    return render_template("history.html", records=records)


@app.route("/history/<int:prediction_id>")
def prediction_detail(prediction_id):
    with get_db_connection() as connection:
        record = connection.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
    if record is None:
        flash("Prediction record not found.", "error")
        return redirect(url_for("history"))
    return render_template("detail.html", record=record)


initialise_database()

if __name__ == "__main__":
    app.run(debug=True)
