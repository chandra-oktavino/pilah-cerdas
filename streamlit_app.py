import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "pilahcerdas_mobilenetv2.keras"
CLASS_NAMES_PATH = APP_DIR / "model" / "class_names.json"

IMG_SIZE = (224, 224)
MAX_FILE_SIZE_MB = 5
LOW_CONFIDENCE_THRESHOLD = 0.60

WASTE_GUIDE = {
    "cardboard": {
        "label_id": "Kardus / Karton",
        "bin_name": "Tong Daur Ulang (Kertas & Karton)",
        "bin_color": "#2563EB",
        "category": "Daur Ulang",
        "impact": "Nilai daur ulang tinggi — dapat diolah menjadi bubur kertas baru.",
        "tips": [
            "Lipat dan pipihkan kardus agar menghemat ruang.",
            "Pastikan kardus kering dan bebas minyak atau sisa makanan.",
            "Lepas lakban atau selotip plastik sebelum disetor ke bank sampah.",
        ],
    },
    "glass": {
        "label_id": "Kaca / Beling",
        "bin_name": "Tong Daur Ulang (Kaca)",
        "bin_color": "#059669",
        "category": "Daur Ulang",
        "impact": "Dapat didaur ulang berulang kali tanpa menurunkan kualitas material.",
        "tips": [
            "Bilas sisa minuman atau makanan di dalam botol/toples kaca.",
            "Pisahkan tutup logam atau plastik dari wadah kaca.",
            "Jika pecah, bungkus dengan koran/kardus tebal dan beri tanda aman.",
        ],
    },
    "metal": {
        "label_id": "Logam / Kaleng",
        "bin_name": "Tong Daur Ulang (Logam)",
        "bin_color": "#D97706",
        "category": "Daur Ulang",
        "impact": "Sangat bernilai ekonomis — hemat energi dibanding tambang baru.",
        "tips": [
            "Kosongkan dan bilas kaleng minuman/makanan agar tidak mengundang hama.",
            "Tekan/pipihkan kaleng aluminium jika memungkinkan.",
            "Waspadai tepi tutup kaleng yang tajam saat mengemas.",
        ],
    },
    "paper": {
        "label_id": "Kertas",
        "bin_name": "Tong Daur Ulang (Kertas)",
        "bin_color": "#2563EB",
        "category": "Daur Ulang",
        "impact": "Membantu mengurangi penebangan pohon untuk produksi kertas baru.",
        "tips": [
            "Simpan di tempat kering agar serat kertas tidak rusak.",
            "Pisahkan kertas berlaminasi plastik atau struk termal.",
            "Hapus klip logam atau staples dalam jumlah banyak.",
        ],
    },
    "plastic": {
        "label_id": "Plastik",
        "bin_name": "Tong Daur Ulang (Plastik)",
        "bin_color": "#EA580C",
        "category": "Daur Ulang",
        "impact": "Perlu waktu ratusan tahun untuk terurai alami; wajib dipilah.",
        "tips": [
            "Kosongkan cairan dan bilas botol/wadah plastik.",
            "Remukkan botol plastik untuk mengurangi volume penyimpanan.",
            "Cek simbol kode resin di bagian bawah untuk memudahkan bank sampah.",
        ],
    },
    "trash": {
        "label_id": "Sampah Residu / Lainnya",
        "bin_name": "Tong Residu (Umum)",
        "bin_color": "#475569",
        "category": "Residu",
        "impact": "Sulit didaur ulang — berakhir di TPA sehingga perlu diminimalkan.",
        "tips": [
            "Pastikan tidak tercampur dengan botol, kaleng, atau kardus bersih.",
            "Buang dalam kantong tertutup ke tempat sampah residu.",
            "Pertimbangkan mengganti barang sekali pakai dengan alternatif guna ulang.",
        ],
    },
}

st.set_page_config(
    page_title="PilahCerdas — Klasifikasi Sampah CNN MobileNetV2",
    page_icon="♻️",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #f4f7f5; }
      .hero-box {
        background: #143326;
        color: #f7faf8;
        padding: 1.4rem 1.8rem;
        border-radius: 16px;
        margin-bottom: 1.4rem;
      }
      .hero-box h1 { margin: 0; font-size: 1.8rem; color: #f7faf8; }
      .hero-box p { margin: 0.35rem 0 0; color: #cfe0d6; font-size: 0.95rem; }
      .bin-card {
        background: #ffffff;
        padding: 0.95rem 1.2rem;
        border-radius: 10px;
        border-left: 6px solid #3f6f52;
        margin: 0.7rem 0;
        box-shadow: 0 2px 10px rgba(20,51,38,0.06);
      }
      .bin-tag {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #55635c;
        letter-spacing: 0.05em;
      }
      .bin-name {
        font-size: 1.05rem;
        font-weight: 700;
        color: #143326;
        margin-top: 2px;
      }
    </style>
    <div class="hero-box">
      <h1>♻️ PilahCerdas</h1>
      <p>Klasifikasi Sampah Rumah Tangga &amp; Panduan Daur Ulang Berbasis CNN MobileNetV2</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model CNN MobileNetV2...")
def load_model_and_classes():
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        class_names = list(WASTE_GUIDE.keys())

    if not MODEL_PATH.exists():
        return None, class_names, (
            "File model belum ditemukan di `model/pilahcerdas_mobilenetv2.keras`. "
            "Pastikan file model hasil training sudah di-push ke folder `model/` di GitHub."
        )

    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        return model, class_names, None
    except Exception as exc:
        return None, class_names, f"Gagal memuat model TensorFlow: {exc}"


def preprocess_pil_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    arr = (arr / 127.5) - 1.0
    return np.expand_dims(arr, axis=0)


model, class_names, model_error = load_model_and_classes()

if model_error:
    st.error(model_error)

col_input, col_result = st.columns(2, gap="large")
pil_img = None

with col_input:
    st.subheader("1. Masukkan Foto Sampah")
    tab_upload, tab_cam = st.tabs(["📁 Unggah File", "📷 Kamera Langsung"])

    with tab_upload:
        uploaded = st.file_uploader(
            "Pilih foto sampah (JPG, PNG, WEBP • Maks. 5 MB)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            if uploaded.size > MAX_FILE_SIZE_MB * 1024 * 1024:
                st.error("Ukuran file melebihi batas maksimal 5 MB.")
            else:
                try:
                    pil_img = Image.open(uploaded)
                    pil_img.load()
                except (UnidentifiedImageError, OSError):
                    st.error("File rusak atau bukan gambar yang valid.")

    with tab_cam:
        cam_photo = st.camera_input("Arahkan kamera ke objek sampah")
        if cam_photo is not None:
            try:
                pil_img = Image.open(cam_photo)
                pil_img.load()
            except (UnidentifiedImageError, OSError):
                st.error("Gagal membaca hasil tangkapan kamera.")

    if pil_img is not None:
        st.image(pil_img, caption="Pratinjau Gambar", use_container_width=True)

with col_result:
    st.subheader("2. Hasil Prediksi & Rekomendasi")

    if pil_img is None:
        st.info(
            "Unggah foto atau ambil gambar melalui kamera untuk melihat label prediksi, "
            "skor kepercayaan (*confidence*), dan panduan pemilahan tong sampah."
        )
        st.write("**Kategori yang didukung:** " + ", ".join(v["label_id"] for v in WASTE_GUIDE.values()))
    elif model is None:
        st.warning("Model belum tersedia sehingga prediksi belum dapat dijalankan.")
    else:
        with st.spinner("Menganalisis gambar dengan CNN MobileNetV2..."):
            batch = preprocess_pil_image(pil_img)
            probs = model.predict(batch, verbose=0)[0]

        top_indices = np.argsort(probs)[::-1]
        best_idx = int(top_indices[0])
        best_class = class_names[best_idx]
        best_conf = float(probs[best_idx])

        guide = WASTE_GUIDE.get(
            best_class,
            {
                "label_id": best_class.title(),
                "bin_name": "Tong Sampah Umum",
                "bin_color": "#475569",
                "category": "Lainnya",
                "impact": "-",
                "tips": ["Periksa kembali jenis material sebelum dibuang."],
            },
        )

        m1, m2 = st.columns([2, 1])
        m1.metric("Prediksi Utama", guide["label_id"])
        m2.metric("Confidence", f"{best_conf * 100:.1f}%")

        st.markdown(
            f"""
            <div class="bin-card" style="border-left-color: {guide['bin_color']};">
              <div class="bin-tag">{guide['category']}</div>
              <div class="bin-name">{guide['bin_name']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if best_conf < LOW_CONFIDENCE_THRESHOLD:
            st.warning(
                "Tingkat kepercayaan rendah (< 60%): objek mungkin buram, terlalu jauh, "
                "atau di luar 6 kategori dataset. Coba ambil ulang dengan pencahayaan lebih jelas."
            )

        st.caption(guide["impact"])

        st.markdown("**3 Probabilitas Teratas**")
        for idx in top_indices[:3]:
            cname = class_names[int(idx)]
            g_item = WASTE_GUIDE.get(cname, {})
            lbl = g_item.get("label_id", cname.title())
            pct = float(probs[int(idx)])
            st.write(f"{lbl} — **{pct * 100:.1f}%**")
            st.progress(min(max(pct, 0.0), 1.0))

        st.markdown("**Panduan Pembuangan & Daur Ulang**")
        for tip in guide["tips"]:
            st.markdown(f"- {tip}")

st.divider()
st.caption(
    "Dataset: [Garbage Image Dataset (Kaggle)](https://www.kaggle.com/datasets/farzadnekouei/trash-type-image-dataset) "
    "(2.527 citra, 6 kelas) • Model: MobileNetV2 Transfer Learning • Proyek UAS Kecerdasan Buatan, D3 Manajemen Informatika, Polinema PSDKU Kediri."
)