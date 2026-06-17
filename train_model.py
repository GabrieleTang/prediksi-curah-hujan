# train_model.py
# Pembangunan Model Random Forest untuk Prediksi Curah Hujan
# Jalankan file ini TERLEBIH DAHULU untuk membuat model

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("PROGRAM TRAINING MODEL RANDOM FOREST")
print("PREDIKSI CURAH HUJAN - BMKG MALANG")
print("="*60)

# 1. IMPORT DATASET
print("\n[1] MEMBACA DATASET...")
df = pd.read_csv('era5land_bmkg_malang_daily_2016_2026.csv')
print(f"    - Total data: {len(df)} baris")
print(f"    - Kolom: {list(df.columns)}")
print(f"\n    5 data pertama:")
print(df.head())

# 2. PREPROCESSING DATA
print("\n[2] PREPROCESSING DATA...")

# Cek missing values
missing = df.isnull().sum().sum()
print(f"    - Missing values: {missing}")

# Pilih fitur untuk prediksi
features = ['TN', 'TX', 'TAVG', 'RH_AVG', 'FF_AVG']
target = 'RR'

print(f"    - Fitur input: {features}")
print(f"    - Target output: {target}")

# Ambil data yang diperlukan
df_clean = df[features + [target]].copy()

# Hapus baris dengan missing values
df_clean = df_clean.dropna()
print(f"    - Data setelah cleaning: {len(df_clean)} baris")

# Statistik deskriptif
print(f"\n    Statistik data:")
print(f"    - TN  : min={df_clean['TN'].min():.1f}, max={df_clean['TN'].max():.1f}, mean={df_clean['TN'].mean():.1f}")
print(f"    - TX  : min={df_clean['TX'].min():.1f}, max={df_clean['TX'].max():.1f}, mean={df_clean['TX'].mean():.1f}")
print(f"    - TAVG: min={df_clean['TAVG'].min():.1f}, max={df_clean['TAVG'].max():.1f}, mean={df_clean['TAVG'].mean():.1f}")
print(f"    - RH  : min={df_clean['RH_AVG'].min():.1f}, max={df_clean['RH_AVG'].max():.1f}, mean={df_clean['RH_AVG'].mean():.1f}")
print(f"    - FF  : min={df_clean['FF_AVG'].min():.2f}, max={df_clean['FF_AVG'].max():.2f}, mean={df_clean['FF_AVG'].mean():.2f}")
print(f"    - RR  : min={df_clean['RR'].min():.1f}, max={df_clean['RR'].max():.1f}, mean={df_clean['RR'].mean():.1f}")

# 3. PISAHKAN DATA TRAINING DAN TESTING
print("\n[3] MEMBAGI DATA TRAINING DAN TESTING...")
X = df_clean[features]
y = df_clean[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"    - Data training: {len(X_train)} sampel (80%)")
print(f"    - Data testing : {len(X_test)} sampel (20%)")

# 4. FEATURE SCALING
print("\n[4] MELAKUKAN FEATURE SCALING...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("    - Scaling completed (StandardScaler)")

# 5. BANGUN MODEL RANDOM FOREST
print("\n[5] MEMBANGUN DAN MELATIH MODEL RANDOM FOREST...")

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)
print("    - Model training selesai!")

# 6. SIMPAN MODEL
print("\n[6] MENYIMPAN MODEL...")
with open('rainfall_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
print("    - Model disimpan sebagai 'rainfall_model.pkl'")

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("    - Scaler disimpan sebagai 'scaler.pkl'")

# Tampilkan feature importance
print("\n[7] FEATURE IMPORTANCE:")
importance = pd.DataFrame({
    'Fitur': features,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

for i, row in importance.iterrows():
    print(f"    - {row['Fitur']}: {row['Importance']:.4f} ({row['Importance']*100:.1f}%)")

print("\n" + "="*60)
print("TRAINING SELESAI! Model siap digunakan.")
print("="*60)
print("\nSelanjutnya, jalankan 'evaluate_model.py' untuk evaluasi")
print("atau 'app.py' untuk menjalankan website.")