"""
Car Price Predictor - Tkinter Desktop App (Simple Version)
============================================================

Loads the trained model bundle (car_price_model.pkl) produced by the
Jupyter notebook and lets a user enter a car's details in a simple form.
The predicted selling price is shown directly below the form.

Run with:
    python car_price_predictor_gui.py

Requirements:
    pip install -r requirements.txt
    (tkinter ships with standard Python on Windows/macOS; on Linux you may
    need: sudo apt-get install python3-tk)

The file "car_price_model.pkl" must be in the same folder as this script
(or update MODEL_PATH below).
"""

import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox

import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "car_price_model.pkl")


# ---------------------------------------------------------------------------
# Load the trained model + preprocessing objects
# ---------------------------------------------------------------------------
def load_model_bundle(path):
    if not os.path.exists(path):
        messagebox.showerror(
            "Model not found",
            f"Could not find '{os.path.basename(path)}'.\n\n"
            "Run the notebook first (it saves this file) and place it "
            "next to this script.",
        )
        sys.exit(1)
    return joblib.load(path)


bundle = load_model_bundle(MODEL_PATH)

model = bundle["model"]
car_name_encoder = bundle["car_name_encoder"]
fuel_type_encoder = bundle["fuel_type_encoder"]
seller_type_encoder = bundle["seller_type_encoder"]
transmission_encoder = bundle["transmission_encoder"]
scaler = bundle["scaler"]
feature_columns = bundle["feature_columns"]

car_names = bundle["car_names"]
fuel_types = bundle["fuel_types"]
seller_types = bundle["seller_types"]
transmissions = bundle["transmissions"]


# ---------------------------------------------------------------------------
# Prediction logic (mirrors the notebook's "predict on new, raw input" step)
# ---------------------------------------------------------------------------
def predict_price(car_name, year, present_price, kms_driven, fuel_type,
                   seller_type, transmission, owner):
    row = pd.DataFrame(
        [[car_name, year, present_price, kms_driven, fuel_type, seller_type,
          transmission, owner]],
        columns=feature_columns,
    )

    row["Car_Name"] = car_name_encoder.transform(row["Car_Name"])
    row["Fuel_Type"] = fuel_type_encoder.transform(row["Fuel_Type"])
    row["Seller_Type"] = seller_type_encoder.transform(row["Seller_Type"])
    row["Transmission"] = transmission_encoder.transform(row["Transmission"])

    scaled = pd.DataFrame(scaler.transform(row), columns=feature_columns)

    return model.predict(scaled)[0]


# ---------------------------------------------------------------------------
# Simple GUI
# ---------------------------------------------------------------------------
class CarPricePredictorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Car Price Predictor")
        self.resizable(True, True)

        container = ttk.Frame(self, padding=20)
        container.pack(fill="both", expand=True)

        ttk.Label(container, text="Car Price Predictor",
                  font=("Segoe UI", 16, "bold")).pack(pady=(0, 15))

        self.vars = {}
        self._add_combobox(container, "Car Name", "car_name", car_names)
        self._add_entry(container, "Year", "year")
        self._add_entry(container, "Present Price (in lakhs)", "present_price")
        self._add_entry(container, "Kilometers Driven", "kms_driven")
        self._add_combobox(container, "Fuel Type", "fuel_type", fuel_types)
        self._add_combobox(container, "Seller Type", "seller_type", seller_types)
        self._add_combobox(container, "Transmission", "transmission", transmissions)
        self._add_combobox(container, "Owner", "owner", ["0", "1", "2", "3"])

        ttk.Button(container, text="Predict Price",
                   command=self.on_predict).pack(fill="x", pady=(15, 5))
        ttk.Button(container, text="Clear",
                   command=self.on_clear).pack(fill="x")

        ttk.Separator(container).pack(fill="x", pady=15)

        ttk.Label(container, text="Predicted Selling Price",
                  font=("Segoe UI", 10)).pack()
        self.result_var = tk.StringVar(value="—")
        ttk.Label(container, textvariable=self.result_var,
                  font=("Segoe UI", 22, "bold"), foreground="#1a7f37").pack(pady=5)

        # Size the window to fit its content (plus a small margin), then
        # center it on screen. This avoids the bottom of the form (the
        # predicted price) being cut off on systems with different fonts
        # or DPI settings.
        self.update_idletasks()
        width = self.winfo_reqwidth() + 20
        height = self.winfo_reqheight() + 20
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        x = (screen_w - width) // 2
        y = (screen_h - height) // 2
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(width, height)

    # ---- helpers to build form rows -----------------------------------
    def _add_entry(self, parent, label, key):
        ttk.Label(parent, text=label).pack(anchor="w")
        var = tk.StringVar()
        ttk.Entry(parent, textvariable=var).pack(fill="x", pady=(0, 8))
        self.vars[key] = var

    def _add_combobox(self, parent, label, key, values):
        ttk.Label(parent, text=label).pack(anchor="w")
        var = tk.StringVar()
        combo = ttk.Combobox(parent, textvariable=var, values=values, state="readonly")
        if values:
            combo.current(0)
        combo.pack(fill="x", pady=(0, 8))
        self.vars[key] = var

    # ---- actions --------------------------------------------------------
    def on_clear(self):
        for key, var in self.vars.items():
            if key not in ("car_name", "fuel_type", "seller_type", "transmission", "owner"):
                var.set("")
        self.result_var.set("—")

    def on_predict(self):
        try:
            car_name = self.vars["car_name"].get()
            year = int(self.vars["year"].get())
            present_price = float(self.vars["present_price"].get())
            kms_driven = int(self.vars["kms_driven"].get())
            fuel_type = self.vars["fuel_type"].get()
            seller_type = self.vars["seller_type"].get()
            transmission = self.vars["transmission"].get()
            owner = int(self.vars["owner"].get())
        except ValueError:
            messagebox.showwarning(
                "Invalid input",
                "Year, Present Price and Kilometers Driven must be valid numbers.",
            )
            return

        try:
            predicted = predict_price(
                car_name, year, present_price, kms_driven,
                fuel_type, seller_type, transmission, owner,
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Prediction failed", str(exc))
            return

        predicted = max(predicted, 0)
        self.result_var.set(f"₹ {predicted:.2f} Lakh")


if __name__ == "__main__":
    app = CarPricePredictorApp()
    app.mainloop()