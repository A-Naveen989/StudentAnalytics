import tkinter as tk
from tkinter import messagebox
from predict import predict_student
from explain import explain_prediction
from explanation_text import generate_explanation
from shap_chart import plot_shap_bar
from dashboard import show_dashboard
import numpy as np

def run_prediction():
    try:
        data = {
            "gender": 1,
            "raisedhands": int(hands.get()),
            "VisITedResources": int(resources.get()),
            "AnnouncementsView": int(announce.get()),
            "Discussion": int(discuss.get()),
            "ParentAnsweringSurvey": 1,
            "ParentschoolSatisfaction": 1,
            "StudentAbsenceDays": 0
        }

        pred, prob = predict_student(data)
        df, shap_vals = explain_prediction(data)

        # normalize shap values
        if isinstance(shap_vals, list):
            vals = shap_vals[1][0]
        elif shap_vals.ndim == 3:
            vals = shap_vals[0, :, 1]
        else:
            vals = shap_vals[0]

        impact = sorted(
            zip(df.columns, vals),
            key=lambda x: abs(float(x[1])),
            reverse=True
        )

        explanation = generate_explanation(impact)

        result = "AT RISK" if pred == 1 else "SAFE"

        messagebox.showinfo(
            "Prediction Result",
            f"Status: {result}\n"
            f"Risk Probability: {round(prob*100,2)}%\n\n"
            f"{explanation}"
        )

        plot_shap_bar(impact)
        show_dashboard(data)

    except Exception as e:
        messagebox.showerror("Error", str(e))


app = tk.Tk()
app.title("Student Risk Predictor")
app.geometry("350x320")

tk.Label(app, text="Hands Raised").pack()
hands = tk.Entry(app)
hands.pack()

tk.Label(app, text="Resources Visited").pack()
resources = tk.Entry(app)
resources.pack()

tk.Label(app, text="Announcements Viewed").pack()
announce = tk.Entry(app)
announce.pack()

tk.Label(app, text="Discussion Participation").pack()
discuss = tk.Entry(app)
discuss.pack()

tk.Button(app, text="Predict Risk", command=run_prediction).pack(pady=20)

app.mainloop()