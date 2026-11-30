# Dashboard Prediksi Churn Pelanggan (Decision Tree vs SVM)

## Struktur
```
churn-dashboard/
├── app/app.py                          <- dashboard Streamlit
├── data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
└── README.md
```

## Cara menjalankan (Windows)
1. Pastikan Python 3.9 - 3.13 terpasang (cek: `python --version`).
2. Buka Terminal / Command Prompt di folder `churn-dashboard`.
3. Buat lingkungan virtual dan pasang library:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
4. Jalankan:
   ```
   streamlit run app/app.py
   ```
5. Browser terbuka otomatis di http://localhost:8501

Pertama kali dijalankan, model dilatih otomatis (sekitar 20-60 detik) dan disimpan di `models_local/`.
Setelah itu dashboard langsung terbuka.

## Cara menjalankan (macOS / Linux)
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

## Opsional
- Kalau kamu menaruh `models/config.json` dari notebook (hasil run kelompokmu), threshold di dashboard
  mengikuti file itu. Kalau tidak ada, dipakai threshold bawaan dari hasil notebook.
- Hyperparameter model ada di bagian `TUNED` di `app/app.py`. Ganti kalau hasil tuning kelompokmu berbeda.
- Untuk memaksa melatih ulang model: hapus folder `models_local/`.

## Masalah umum
- `streamlit: command not found`: lingkungan virtual belum aktif, ulangi langkah 3.
- Port 8501 terpakai: `streamlit run app/app.py --server.port 8502`.
- File CSV tidak ditemukan: taruh di `data/raw/` dengan nama persis `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
