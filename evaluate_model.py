# evaluate_model.py
# Evaluasi Model Random Forest
# Jalankan SETELAH train_model.py

import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import (
    mean_squared_error, 
    mean_absolute_error, 
    r2_score,
    confusion_matrix,
    classification_report,
    accuracy_score
)
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Untuk mengatasi encoding di Windows
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("="*60)
print("EVALUASI MODEL RANDOM FOREST")
print("PREDIKSI CURAH HUJAN - BMKG MALANG")
print("="*60)

# Load data
print("\n[1] MEMBACA DATASET...")
df = pd.read_csv('era5land_bmkg_malang_daily_2016_2026.csv')
print(f"    - Total data: {len(df)} baris")

# Threshold untuk klasifikasi (hujan = curah hujan > 1 mm)
THRESHOLD = 1.0
print(f"    - Threshold hujan: > {THRESHOLD} mm")

# Persiapan fitur dan target
features = ['TN', 'TX', 'TAVG', 'RH_AVG', 'FF_AVG']
target = 'RR'

X = df[features]
y_reg = df[target]
y_cls = (df[target] > THRESHOLD).astype(int)  # Binary: 1 = hujan, 0 = tidak hujan

# Split data
X_train, X_test, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)
_, _, y_train_cls, y_test_cls = train_test_split(
    X, y_cls, test_size=0.2, random_state=42
)

print(f"    - Data uji (regression): {len(y_test_reg)} sampel")
print(f"    - Data uji (classification): {len(y_test_cls)} sampel")

# Load model dan scaler
print("\n[2] MEMUAT MODEL...")
with open('rainfall_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
print("    - Model dan scaler berhasil dimuat")

# Scaling data uji
X_test_scaled = scaler.transform(X_test)

# Lakukan prediksi
print("\n[3] MELAKUKAN PREDIKSI...")
y_pred_reg = model.predict(X_test_scaled)
y_pred_cls = (y_pred_reg > THRESHOLD).astype(int)
print("    - Prediksi selesai")

# ============ REGRESSION METRICS ============
print("\n" + "="*60)
print("HASIL EVALUASI - REGRESSION (Prediksi Nilai Curah Hujan)")
print("="*60)

mse = mean_squared_error(y_test_reg, y_pred_reg)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_reg, y_pred_reg)
r2 = r2_score(y_test_reg, y_pred_reg)

print(f"\nMSE  (Mean Squared Error)  : {mse:.4f}")
print(f"RMSE (Root Mean Squared Error): {rmse:.4f} mm")
print(f"MAE  (Mean Absolute Error) : {mae:.4f} mm")
print(f"R-squared (R2)             : {r2:.4f}")

# ============ CLASSIFICATION METRICS ============
print("\n" + "="*60)
print("HASIL EVALUASI - CLASSIFICATION (Hujan vs Tidak Hujan)")
print("="*60)

accuracy = accuracy_score(y_test_cls, y_pred_cls)
print(f"\nAccuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")

# Confusion Matrix
print("\n" + "-"*40)
print("CONFUSION MATRIX:")
print("-"*40)
cm = confusion_matrix(y_test_cls, y_pred_cls)
print("\n                 Predicted")
print("              Tidak Hujan  Hujan")
print(f"   Actual")
print(f"   Tidak Hujan    {cm[0,0]:>6}     {cm[0,1]:>5}")
print(f"   Hujan          {cm[1,0]:>6}     {cm[1,1]:>5}")

# Classification Report
print("\n" + "-"*40)
print("CLASSIFICATION REPORT:")
print("-"*40)
print(classification_report(y_test_cls, y_pred_cls, 
      target_names=['Tidak Hujan', 'Hujan']))

# ============ ANALISIS ============
print("\n" + "="*60)
print("ANALISIS HASIL EVALUASI")
print("="*60)

print(f"\n1. Statistik Data Uji:")
print(f"   - Rata-rata curah hujan aktual : {y_test_reg.mean():.2f} mm")
print(f"   - Rata-rata curah hujan prediksi: {y_pred_reg.mean():.2f} mm")
print(f"   - Standar deviasi aktual       : {y_test_reg.std():.2f} mm")
print(f"   - Standar deviasi prediksi     : {y_pred_reg.std():.2f} mm")

print(f"\n2. Distribusi Klasifikasi:")
total = len(y_test_cls)
hujan_aktual = y_test_cls.sum()
hujan_prediksi = y_pred_cls.sum()
print(f"   - Hujan (aktual)  : {hujan_aktual} ({hujan_aktual/total*100:.1f}%)")
print(f"   - Hujan (prediksi): {hujan_prediksi} ({hujan_prediksi/total*100:.1f}%)")

# Analisis kelayakan
print(f"\n3. Analisis Kelayakan Model:")

if r2 >= 0.7:
    status = "SANGAT BAIK"
    rekomendasi = "Model sangat layak digunakan untuk prediksi"
    warna = "[OK]"
elif r2 >= 0.5:
    status = "BAIK"
    rekomendasi = "Model layak digunakan dengan catatan perlu monitoring"
    warna = "[WARNING]"
elif r2 >= 0.3:
    status = "CUKUP"
    rekomendasi = "Model perlu peningkatan fitur atau hyperparameter tuning"
    warna = "[NOTE]"
else:
    status = "KURANG"
    rekomendasi = "Model perlu perbaikan signifikan"
    warna = "[ERROR]"

print(f"   {warna} R-squared Score: {r2:.4f} ({status})")
print(f"   {warna} Accuracy (klasifikasi): {accuracy:.4f} ({accuracy*100:.1f}%)")
print(f"   {warna} Rekomendasi: {rekomendasi}")

# Interpretasi berdasarkan RMSE relative terhadap mean
rmse_rel = rmse / y_test_reg.mean() * 100
print(f"\n4. Error Relatif:")
print(f"   - RMSE relatif terhadap rata-rata: {rmse_rel:.1f}%")
if rmse_rel < 30:
    print("   - Error relatif kecil -> Model cukup akurat")
elif rmse_rel < 50:
    print("   - Error relatif sedang -> Model cukup baik")
else:
    print("   - Error relatif besar -> Model perlu perbaikan")

print("\n" + "="*60)
print("EVALUASI SELESAI!")
print("="*60)

# Simpan hasil evaluasi ke file
print("\nMenyimpan hasil evaluasi ke 'evaluation_results.txt'...")
with open('evaluation_results.txt', 'w', encoding='utf-8') as f:
    f.write("="*60 + "\n")
    f.write("HASIL EVALUASI MODEL RANDOM FOREST\n")
    f.write("PREDIKSI CURAH HUJAN\n")
    f.write("="*60 + "\n\n")
    f.write("REGRESSION METRICS:\n")
    f.write(f"  MSE : {mse:.4f}\n")
    f.write(f"  RMSE: {rmse:.4f} mm\n")
    f.write(f"  MAE : {mae:.4f} mm\n")
    f.write(f"  R2  : {r2:.4f}\n\n")
    f.write("CLASSIFICATION METRICS:\n")
    f.write(f"  Accuracy: {accuracy:.4f}\n\n")
    f.write("CONFUSION MATRIX:\n")
    f.write(f"  [[{cm[0,0]}, {cm[0,1]}]\n")
    f.write(f"   [{cm[1,0]}, {cm[1,1]}]]\n")
    f.write("\nANALISIS:\n")
    f.write(f"  Status Model: {status}\n")
    f.write(f"  Rekomendasi: {rekomendasi}\n")
print("    - Selesai (evaluation_results.txt)")

print("\nSekarang jalankan 'app.py' untuk menjalankan website prediksi.")