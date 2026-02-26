import tkinter as tk
from tkinter import messagebox
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# -----------------------
# Simulated Behaviour Data
# -----------------------

np.random.seed(42)
days = 30

data = pd.DataFrame({
    "Sleep_Hours": np.concatenate([
        np.random.normal(7, 0.5, 14),
        np.random.normal(5, 0.8, 16)
    ]),
    "Screen_Time": np.concatenate([
        np.random.normal(4, 0.5, 14),
        np.random.normal(7, 1, 16)
    ]),
    "Activity_Level": np.concatenate([
        np.random.normal(6000, 500, 14),
        np.random.normal(3000, 700, 16)
    ])
})

# -----------------------
# AI MODEL FUNCTION
# -----------------------

def run_analysis():
    baseline = data.iloc[:14]
    monitoring = data.iloc[14:].copy()

    scaler = StandardScaler()
    scaled_baseline = scaler.fit_transform(
        baseline[["Sleep_Hours","Screen_Time","Activity_Level"]]
    )

    model = IsolationForest(contamination=0.15, random_state=42)
    model.fit(scaled_baseline)

    scaled_monitor = scaler.transform(
        monitoring[["Sleep_Hours","Screen_Time","Activity_Level"]]
    )

    predictions = model.predict(scaled_monitor)
    scores = model.decision_function(scaled_monitor)

    monitoring["Anomaly"] = predictions
    monitoring["Risk_Score"] = -scores

    monitoring["Deviation_Flag"] = monitoring["Anomaly"].apply(
        lambda x: 1 if x == -1 else 0
    )

    sustained_days = monitoring["Deviation_Flag"].rolling(3).sum().max()
    avg_risk = round(monitoring["Risk_Score"].mean(), 2)

    result_label.config(text=f"Average Risk Score: {avg_risk}")

    if sustained_days >= 3:
        messagebox.showwarning(
            "Ethical Alert",
            "⚠ Sustained behavioural deviation detected.\n\n"
            "Recommendation: Professional screening advised."
        )
    else:
        messagebox.showinfo(
            "Status",
            "Behaviour within adaptive baseline."
        )

# -----------------------
# GRAPH FUNCTION
# -----------------------

def show_graph():
    plt.figure()
    plt.plot(data["Sleep_Hours"], label="Sleep")
    plt.plot(data["Screen_Time"], label="Screen Time")
    plt.axvline(14, linestyle="--")
    plt.legend()
    plt.title("Behaviour Trends (Day 1-14 Baseline)")
    plt.show()

# -----------------------
# GUI SETUP
# -----------------------

root = tk.Tk()
root.title("BEHAVION - Edge AI Behaviour Monitoring")
root.geometry("500x400")

title = tk.Label(root, text="BEHAVION", font=("Arial", 20, "bold"))
title.pack(pady=10)

subtitle = tk.Label(root, text="Privacy-Preserving Edge AI Framework")
subtitle.pack()

analyze_button = tk.Button(
    root,
    text="Run Behaviour Analysis",
    command=run_analysis,
    height=2,
    width=25
)
analyze_button.pack(pady=20)

graph_button = tk.Button(
    root,
    text="Show Behaviour Graph",
    command=show_graph,
    height=2,
    width=25
)
graph_button.pack(pady=10)

tk.Label(root, text="Daily Mood Check (Optional)").pack(pady=10)

mood_slider = tk.Scale(root, from_=1, to=10, orient=tk.HORIZONTAL)
mood_slider.pack()

result_label = tk.Label(root, text="")
result_label.pack(pady=20)

footer = tk.Label(
    root,
    text="Note: Does NOT diagnose. Detects sustained behavioural deviation.",
    font=("Arial", 8)
)
footer.pack(side="bottom")

root.mainloop()