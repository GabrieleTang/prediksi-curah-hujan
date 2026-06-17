# app.py
# Flask Web Application untuk Prediksi Curah Hujan
# Jalankan SETELAH train_model.py

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Load model dan scaler
print("Memuat model...")
try:
    with open('rainfall_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("✓ Model berhasil dimuat")
except FileNotFoundError:
    print("✗ File 'rainfall_model.pkl' tidak ditemukan!")
    print("  Silakan jalankan 'train_model.py' terlebih dahulu")
    exit(1)

try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("✓ Scaler berhasil dimuat")
except FileNotFoundError:
    print("✗ File 'scaler.pkl' tidak ditemukan!")
    print("  Silakan jalankan 'train_model.py' terlebih dahulu")
    exit(1)

print("\n" + "="*50)
print("WEBSITE PREDIKSI CURAH HUJAN")
print("Akses di: http://127.0.0.1:5000")
print("="*50 + "\n")

@app.route('/')
def home():
    """Halaman utama website"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint untuk prediksi dari form"""
    try:
        # Ambil data dari form
        tn = float(request.form.get('tn', 20.5))
        tx = float(request.form.get('tx', 27.0))
        tavg = float(request.form.get('tavg', 23.5))
        rh_avg = float(request.form.get('rh_avg', 85.0))
        ff_avg = float(request.form.get('ff_avg', 0.8))
        
        # Validasi input
        if tn < 10 or tn > 30:
            return render_template('index.html', error="Suhu minimum harus antara 10-30°C")
        if tx < 20 or tx > 40:
            return render_template('index.html', error="Suhu maksimum harus antara 20-40°C")
        if rh_avg < 30 or rh_avg > 100:
            return render_template('index.html', error="Kelembaban harus antara 30-100%")
        if ff_avg < 0 or ff_avg > 5:
            return render_template('index.html', error="Kecepatan angin harus antara 0-5 m/s")
        
        # Buat array input
        input_data = np.array([[tn, tx, tavg, rh_avg, ff_avg]])
        
        # Scaling
        input_scaled = scaler.transform(input_data)
        
        # Prediksi
        prediction = model.predict(input_scaled)[0]
        prediction = max(0, prediction)  # Curah hujan tidak bisa negatif
        
        # Klasifikasi (hujan/tidak hujan)
        THRESHOLD = 1.0
        is_rainy = prediction > THRESHOLD
        
        # Interpretasi hasil
        if is_rainy:
            if prediction < 5:
                status = "Hujan Ringan"
                icon = "🌧️"
                color = "#4a90e2"
                saran = "Bawa payung saat bepergian"
            elif prediction < 20:
                status = "Hujan Sedang"
                icon = "🌧️🌧️"
                color = "#e67e22"
                saran = "Bawa payung dan jas hujan, waspadai genangan"
            elif prediction < 50:
                status = "Hujan Lebat"
                icon = "🌧️🌧️🌧️"
                color = "#e74c3c"
                saran = "Waspada banjir, kurangi aktivitas di luar ruangan"
            else:
                status = "Hujan Ekstrem"
                icon = "⚠️🌧️⚠️"
                color = "#c0392b"
                saran = "SIAGA! Hindari bepergian, waspadai bencana hidrometeorologi"
        else:
            status = "Tidak Hujan"
            icon = "☀️"
            color = "#27ae60"
            saran = "Nikmati cuaca cerah"
        
        return render_template('index.html',
                             prediction=f"{prediction:.1f}",
                             status=status,
                             icon=icon,
                             color=color,
                             saran=saran,
                             tn=tn, tx=tx, tavg=tavg,
                             rh_avg=rh_avg, ff_avg=ff_avg)
    
    except ValueError as e:
        return render_template('index.html', error=f"Input tidak valid: {str(e)}")
    except Exception as e:
        return render_template('index.html', error=f"Terjadi kesalahan: {str(e)}")

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint untuk prediksi (format JSON)"""
    try:
        data = request.get_json()
        
        # Validasi input
        required_fields = ['tn', 'tx', 'tavg', 'rh_avg', 'ff_avg']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Field {field} tidak ditemukan'}), 400
        
        # Ekstrak data
        tn = float(data['tn'])
        tx = float(data['tx'])
        tavg = float(data['tavg'])
        rh_avg = float(data['rh_avg'])
        ff_avg = float(data['ff_avg'])
        
        # Prediksi
        input_data = np.array([[tn, tx, tavg, rh_avg, ff_avg]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        prediction = max(0, prediction)
        
        return jsonify({
            'success': True,
            'rainfall_mm': round(prediction, 1),
            'is_rainy': prediction > 1.0,
            'status': 'Hujan' if prediction > 1.0 else 'Tidak Hujan'
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)