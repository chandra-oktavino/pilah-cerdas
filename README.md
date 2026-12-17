# PilahCerdas — Klasifikasi Citra Sampah Rumah Tangga (CNN MobileNetV2)

Proyek **UAS Kecerdasan Buatan** (D3 Manajemen Informatika, Politeknik Negeri Malang PSDKU Kediri).
Aplikasi web berbasis **Flask** dan **CNN MobileNetV2 (Transfer Learning)** yang mengklasifikasikan foto sampah rumah tangga ke dalam 6 kategori sekaligus memberikan **panduan pemilahan tong sampah & daur ulang** dalam Bahasa Indonesia.

## 1. Permasalahan Nyata & Inovasi

- **Permasalahan nyata:** Banyak rumah tangga masih mencampur sampah daur ulang dengan sampah residu karena bingung menentukan kategori dan cara penanganan yang tepat sebelum dibuang atau disetor ke bank sampah.
- **Inovasi & pembeda dari aplikasi sejenis:**
  1. **Output yang langsung dapat ditindaklanjuti:** Tidak berhenti pada label teknis (`plastic`, `paper`, dll.), tetapi menerjemahkannya ke **kategori tong sampah (Daur Ulang vs Residu)**, dampak lingkungan, dan langkah persiapan praktis (bilas, pipihkan, bungkus pecahan kaca).
  2. **Peringatan kepercayaan rendah (*Low-Confidence Guard*):** Menampilkan peringatan jika skor *confidence* `< 60%` agar pengguna tidak langsung mempercayai tebakan untuk gambar buram atau objek di luar dataset.
  3. **Penanganan *class imbalance* eksplisit:** Kelas `trash` hanya berjumlah 137 citra dibanding `paper` (594 citra), sehingga pelatihan menerapkan `class_weight='balanced'` dan augmentasi.
  4. **Dual input:** Mendukung **unggah file** (*drag & drop*) dan **kamera/webcam langsung** dari browser.
- **Keterbatasan saat ini:** Dataset belum mencakup kategori sampah organik basah (sisa makanan) atau limbah B3 (baterai/elektronik), serta sensitif terhadap latar belakang ramai atau pencahayaan sangat gelap.
- **Rencana pengembangan:** Menambah dataset lokal Indonesia (organik & B3), migrasi ke deteksi multi-objek (YOLO) untuk memindai banyak sampah sekaligus, serta konversi ke TensorFlow Lite untuk aplikasi Android *offline*.

## 2. Sumber & Karakteristik Dataset (Kaggle)

- **Nama dataset:** Garbage Image Dataset (Farzad Nekouei)
- **Tautan Kaggle:** https://www.kaggle.com/datasets/farzadnekouei/trash-type-image-dataset
- **Total citra:** **2.527 citra JPEG** (dimensi asli **512×384 piksel**)
- **Distribusi kelas:**

| Kelas         | Label Bahasa Indonesia  | Jumlah Citra | Kategori Tong |
| :------------ | :---------------------- | :----------: | :------------ |
| `cardboard` | Kardus / Karton         |     403     | Daur Ulang    |
| `glass`     | Kaca / Beling           |     501     | Daur Ulang    |
| `metal`     | Logam / Kaleng          |     410     | Daur Ulang    |
| `paper`     | Kertas                  |     594     | Daur Ulang    |
| `plastic`   | Plastik                 |     482     | Daur Ulang    |
| `trash`     | Sampah Residu / Lainnya |     137     | Residu        |

## 3. Preprocessing, Augmentasi & Pembagian Data

- **Resize & RGB:** Seluruh citra diubah ukurannya ke `224×224×3` piksel sesuai spesifikasi input MobileNetV2.
- **Normalisasi:** Menggunakan `mobilenet_v2.preprocess_input` untuk memetakan nilai piksel `[0, 255]` ke `[-1, 1]`.
- **Augmentasi (hanya pada *training set*):** *RandomFlip (horizontal)*, *RandomRotation (0.12)*, *RandomZoom (0.12)*, dan *RandomContrast (0.15)* agar model lebih tahan terhadap variasi sudut dan pencahayaan.
- **Pembagian data (*stratified*):** **70% Training / 15% Validation / 15% Testing** untuk menjaga proporsi kelas minoritas `trash` tetap konsisten di ketiga subset.

## 4. Arsitektur & Pelatihan Model

- **Backbone:** `MobileNetV2` (*Transfer Learning*, bobot awal ImageNet, `include_top=False`) — dipilih karena cepat, ringan di CPU server web, dan akurat pada dataset berukuran menengah.
- **Classification Head:** `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(128, ReLU)` → `Dropout(0.2)` → `Dense(6, Softmax)`.
- **Strategi 2 Tahap:**
  1. **Feature Extraction** (15 epoch maks, `lr=1e-3`, backbone dibekukan).
  2. **Fine-Tuning** (10 epoch maks, `lr=1e-5`, 30 layer terakhir dibuka).
- **Callbacks:** `EarlyStopping`, `ReduceLROnPlateau`, dan `ModelCheckpoint` (`val_accuracy` terbaik).
