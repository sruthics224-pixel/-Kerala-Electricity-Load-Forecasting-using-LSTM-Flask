import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
import pickle

df = pd.read_csv('kerala_electricity_1yr.csv')

df['Load_t-1'] = df['load_MW'].shift(1)
df['Load_t-24'] = df['load_MW'].shift(24)

df = df.dropna()

features = ['Load_t-1', 'Load_t-24', 'temperature_C', 'humidity_percent', 'weekend', 'festival']
X = df[features]
y = df['load_MW']

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestRegressor()
model.fit(X_scaled, y)

pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))

print("Model Training Completed & Saved!")
