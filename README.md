# PIRvision — Streamlit Deployment

## Isi
- `app.py`: aplikasi dashboard, visualisasi sinyal, prediksi satu window, prediksi batch CSV, dan analisis dataset.
- `requirements.txt`: dependensi.
- `models/`: tempat file model hasil training.

## Penting: tambahkan model hasil notebook
Notebook menyimpan bundle model pada `models/pir_rf_final.joblib`. Salin file tersebut ke folder `models/` pada project ini. Bundle harus memuat:
- `pipeline`
- `features`
- `classes`
- metadata lainnya seperti pada cell TRAIN 5.

Folder yang diharapkan:
```
PIRvision_Streamlit/
├── app.py
├── requirements.txt
├── README.md
└── models/
    └── pir_rf_final.joblib
```

File model tidak disertakan dalam paket ini karena notebook yang diunggah hanya berisi kode dan output; artefak `.joblib` hasil training tidak ikut terlampir. Jangan membuat model dummy untuk menggantikannya.

## Jalankan lokal
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Format input
### Satu window
Masukkan tepat 55 angka yang mewakili `PIR_1` sampai `PIR_55`, dipisahkan koma/spasi/baris baru.

### CSV batch
CSV harus memiliki kolom `PIR_1`, `PIR_2`, ..., `PIR_55`. Satu baris = satu window (4 detik).

## Deploy ke Streamlit Community Cloud
1. Upload folder project ke repository GitHub.
2. Pastikan `app.py`, `requirements.txt`, dan `models/pir_rf_final.joblib` tersedia di repository (perhatikan batas ukuran file GitHub).
3. Buka Streamlit Community Cloud dan pilih repository, branch, serta `app.py`.
4. Deploy.

## Batasan versi ini
- Prediksi berjalan dari data window yang diunggah atau dimasukkan manual, bukan streaming sensor real-time.
- Output brightness 0%, 35%, dan 100% adalah simulasi rekomendasi.
- Integrasi ESP32, TEMT6000, dan LED WS2812B belum dibuat.
- Evaluasi yang ditampilkan berasal dari out-of-fold validation pada notebook, bukan hasil pengujian live deployment.
