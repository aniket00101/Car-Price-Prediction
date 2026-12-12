# Car Price Predictor

Predicts the resale (selling) price of a used car from its details (name, year,
present price, kilometers driven, fuel type, seller type, transmission, and
ownership history) using a Random Forest regression model trained on
`car_data.csv`.

## Files

| File | Description |
|---|---|
| `car_price_model.ipynb` | Jupyter notebook: loads the data, cleans it, encodes categorical columns, scales features, trains and compares several regression models, and saves the final model. |
| `car_data.csv` | Training dataset used by the notebook. |
| `car_price_model.pkl` | Saved model bundle produced by the notebook (the trained model + encoders + scaler). Required by the GUI app. |
| `car_price_predictor_gui.py` | Tkinter desktop app — enter a car's details and get an instant predicted price. |
| `requirements.txt` | Python package dependencies. |

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
   `tkinter` is not in `requirements.txt` because it isn't a pip package — it
   ships with standard Python on Windows/macOS. On Linux, if it's missing:
   ```
   sudo apt-get install python3-tk
   ```

2. Keep all files in the **same folder**.

## Usage

### Re-train the model (optional)

Open `car_price_model.ipynb` in Jupyter and run all cells top to bottom. The
last cell saves a fresh `car_price_model.pkl` in the same folder. You only
need to do this if you change the dataset or want to retrain.

### Run the desktop app

```
python car_price_predictor_gui.py
```

Fill in the car's details and click **Predict Price**. The predicted selling
price (in lakhs) is shown below the form. `car_price_model.pkl` must be
present in the same folder — the app loads it on startup.

## Notes

- The dropdown fields (Car Name, Fuel Type, Seller Type, Transmission, Owner)
  are restricted to values the model was trained on, so predictions stay
  reliable.
- Predicted prices are estimates based on historical data and should be used
  only as a guide.
