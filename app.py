from flask import Flask, render_template
import pandas as pd
import pickle

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

df = pd.read_csv('kerala_electricity_1yr.csv')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/forecast')
def forecast():
    df_sorted = df.sort_values('datetime')   # ensure time order

    df_sorted['Load_t-1'] = df_sorted['load_MW'].shift(1)
    df_sorted['Load_t-24'] = df_sorted['load_MW'].shift(24)

    df_model = df_sorted.dropna()

    features = ['Load_t-1', 'Load_t-24', 'temperature_C', 'humidity_percent', 'weekend', 'festival']
    X_all = df_model[features]

    last_sample = X_all.tail(1)     # <-- latest valid row for prediction

    X_scaled = scaler.transform(last_sample)

    prediction = model.predict(X_scaled)[0]
    prediction = round(prediction, 2)

    return render_template('index.html', output=prediction)

if __name__ == '__main__':
    app.run(debug=True)
