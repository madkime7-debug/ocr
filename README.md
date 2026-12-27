# PolaLab — Website Interaktif OCR (SVM & KNN) & Steganografi LSB

Aplikasi web interaktif yang dibangun dari sistem utama pada **`Mini_Proyek_pengenalan_pola (1).ipynb`**.

## Fitur Utama

1. **Deteksi OCR (Huruf, Angka & Kalimat)**
   - **3 mode input**: Unggah gambar (drag & drop / `Ctrl+V`), **Kanvas Tulis** manual, dan **Ketik → Gambar** untuk uji cepat.
   - Prediksi otomatis secara paralel dengan **SVM (RBF, C=10)** dan **KNN (k=3, distance-weighted)** menggunakan ekstraksi fitur **HOG** identik (`32×32`, `orientations=9`, `pixels_per_cell=(8,8)`, `cells_per_block=(2,2)`, `L2-Hys`, `transform_sqrt=True` → 324 dimensi).
   - Mendukung teks satu baris maupun **multi-baris & deteksi spasi kata**.
   - Visualisasi lengkap: perbandingan bounding box (`SVM | KNN`), tampilan **Binarisasi Otsu**, dan inspektor **ROI 32×32 + Peta HOG** per karakter beserta probabilitas **Top-3**.
   - Tombol **Salin**, **Bacakan Suara (TTS)**, dan pintasan kirim hasil ke tab **Sisipkan Pesan**.

2. **Sisipkan Pesan (Steganografi LSB)**
   - Menyembunyikan karakter atau kalimat rahasia ke dalam *Least Significant Bit* (LSB) gambar sampul.
   - 100% kompatibel dengan fungsi `embed_lsb` / `extract_lsb` di notebook (`DELIMITER = "###END###"`, big-endian 8-bit).
   - Dilengkapi indikator **kapasitas penyimpanan** real-time, metrik **PSNR (dB)**, **MSE**, **jumlah piksel berubah**, verifikasi **round-trip otomatis**, slider **Geser Banding**, tampilan berdampingan, dan **Peta Perbedaan LSB**.
   - Output diunduh dalam format lossless **PNG** atau langsung diuji di tab **Baca Pesan**.

3. **Baca Pesan (Ekstraksi Steganografi LSB)**
   - Membaca pesan rahasia dari file citra stego `.png` (baik buatan PolaLab maupun buatan Google Colab `.ipynb`).
   - Peringatan otomatis apabila pengguna mengunggah gambar berformat *lossy* (JPG/WEBP).
   - Tombol **Salin**, **Bacakan Suara (TTS)**, **Unduh .txt**, dan konversi ke gambar uji OCR.

4. **Evaluasi Model & Arsitektur**
   - Grafik perbandingan **Akurasi**, **Macro F1**, dan **Weighted F1** antara SVM dan KNN.
   - Daftar pasangan kesalahan terbanyak (menyoroti kemiripan `0` vs `O`).
   - Tabel metrik lengkap 36 kelas (`0–9` & `A–Z`) dengan filter cepat dan diagram alur kedua pipeline.

## Cara Menjalankan

### 1. Instal Dependensi (sekali saja)
```bash
pip install -r requirements.txt
```

### 2. Latih Model OCR (sekali saja)
Secara default model sudah siap dilatih secara lokal tanpa menunggu unduhan besar:
```bash
python train_models.py --source local
```
Atau jika koneksi internet cepat dan ingin melatih ulang langsung dengan dataset Kaggle `preatcher/standard-ocr-dataset` seperti di Google Colab:
```bash
pip install scikit-image kagglehub
python train_models.py --source kaggle
```
Model akan disimpan ke folder `models/` (`model_ocr_svm.pkl`, `model_ocr_knn.pkl`, dan `metrics.json`).

> Catatan: `backend/hog_utils.py` otomatis memakai `skimage.feature.hog` apabila `scikit-image` tersedia, dan fallback ke implementasi HOG NumPy/OpenCV yang identik secara matematis (324 fitur) jika belum terinstal.

### 3. Jalankan Website
Klik dua kali **`START_WEB.bat`**, atau jalankan melalui terminal:
```bash
python run.py
```
Kemudian buka browser di: **`http://127.0.0.1:8000`**

## Deploy ke Vercel (Opsi 1 — 100% Serverless & Ringan)

Proyek ini sudah dikonfigurasi agar berjalan **100% di Vercel** tanpa `scipy`, `scikit-learn`, `joblib`, atau `opencv-python` (total dependensi turun dari ~347 MB menjadi **~68 MB**, jauh di bawah batas 250 MB Vercel, dengan akurasi & probabilitas **identik**).

- Entry point Vercel: `api/index.py` (memakai `backend/ocr_lite.py`, `backend/stego_lite.py`, `backend/hog_lite.py`, `backend/lite_image.py`, `backend/lite_models.py`)
- Bobot model terkompresi: `models/model_ocr_lite.npz` (~1.93 MB)
- Dependensi Vercel: `requirements.txt` (`Flask`, `flask-cors`, `numpy`, `pillow`)
- Dependensi pelatihan lokal: `requirements-local.txt`

Langkah deploy:
1. Push folder ini ke repository **GitHub** baru (file `.pkl` dan notebook otomatis dikecualikan lewat `.gitignore` / `.vercelignore`).
2. Buka [vercel.com/new](https://vercel.com/new) → **Import** repository GitHub tersebut → klik **Deploy** (tidak perlu ubah pengaturan apa pun karena sudah ada `vercel.json`).
3. Jika suatu saat melatih ulang model dengan `python train_models.py --source kaggle`, jalankan juga:
   ```bash
   python export_models_npz.py
   ```
   lalu push ulang `models/model_ocr_lite.npz` dan `models/metrics.json` ke GitHub.

> Catatan: Batas payload upload request Vercel Serverless adalah ~4.5 MB, sehingga backend Vercel otomatis membatasi unggahan maksimal 4 MB.

## Struktur Folder

```
├── Mini_Proyek_pengenalan_pola (1).ipynb  # Notebook sistem utama
├── train_models.py                         # Skrip pelatihan SVM & KNN (HOG)
├── run.py                                  # Entry point server web
├── START_WEB.bat                           # Peluncur satu klik (Windows)
├── requirements.txt
├── backend/
│   ├── main.py                             # API FastAPI & static server
│   ├── ocr_engine.py                       # Pipeline HOG + SVM/KNN + segmentasi
│   └── stego_engine.py                     # Engine Steganografi LSB (NumPy)
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── models/                                 # File .pkl dan metrics.json
└── samples/                                # Gambar contoh otomatis
```
