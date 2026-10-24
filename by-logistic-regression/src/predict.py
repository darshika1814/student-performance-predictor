import joblib
import pandas as pd

MODEL_PATH = "by-logistic-regression/models/student_performance_prediction.pkl"

def predict_performance(student_data):
    model = joblib.load(MODEL_PATH)
    student_df = pd.DataFrame([student_data])
    prediction = model.predict(student_df)[0]

    if prediction == 1:
        return "Pass"
    else:
        return "Fail"


if __name__ == "__main__":

    student = {
        "age": 17,
        "studytime": 3,
        "failures": 0,
        "absences": 5,
        "Medu": 3,
        "Fedu": 2,
        "famrel": 4,
        "freetime": 3,
        "goout": 3,
        "health": 4,
        "schoolsup": "yes",
        "higher": "yes"
    }

    result = predict_performance(student)
    print("===== Student Performance Prediction =====")
    print(f"Prediction: {result}")