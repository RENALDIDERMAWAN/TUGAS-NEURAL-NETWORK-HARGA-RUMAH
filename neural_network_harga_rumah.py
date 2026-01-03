import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

data = {
    'Tahun': [2015, 2016, 2017, 2018, 2019, 2020],
    'Luas': [60, 70, 80, 90, 100, 110],
    'Kamar': [2, 3, 3, 4, 4, 5],
    'Harga': [350, 420, 480, 550, 620, 700]
}

df = pd.DataFrame(data)

X = df[['Tahun', 'Luas', 'Kamar']]
y = df['Harga']


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


model = MLPRegressor(
    hidden_layer_sizes=(10, 10),
    activation='relu',
    solver='adam',
    max_iter=2000,
    random_state=42
)


model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)

print("Mean Squared Error:", mse)


print("\n=== INPUT DATA RUMAH ===")

tahun = int(input("Masukkan tahun: "))
luas = float(input("Masukkan luas rumah (m2): "))
kamar = int(input("Masukkan jumlah kamar: "))


input_rumah = np.array([[tahun, luas, kamar]])


input_rumah_scaled = scaler.transform(input_rumah)


hasil_prediksi = model.predict(input_rumah_scaled)

print("\n=== HASIL PREDIKSI ===")
print(f"Prediksi Harga Rumah: Rp {hasil_prediksi[0]:,.2f} Juta")
