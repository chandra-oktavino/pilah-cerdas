import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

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
        "bin_color": "#3B82F6",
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
        "bin_color": "#10B981",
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
        "bin_color": "#F59E0B",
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
        "bin_color": "#3B82F6",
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
        "bin_color": "#F97316",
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
        "bin_color": "#64748B",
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
    page_title="PilahCerdas — Klasifikasi Sampah CNN",
    page_icon="♻️",
    layout="wide",
)

# Hanya styling header & kartu aksen tanpa mengubah background tema Streamlit
st.markdown(
    """
    <style>
      .hero-banner {
        background: linear-gradient(120deg, #143326 0%, #24543f 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
      }
      .hero-banner h1 {
        margin: 0;
        font-size: 1.9rem;
        color: #f7faf8;
        font-weight: 700;
      }
      .hero-banner p {
        margin: 0.35rem 0 0;
        color: #d1e3d8;
        font-size: 0.96rem;
      }
      .preview-frame {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 10px;
        margin-top: 12px;
        text-align: center;
      }
      .preview-frame img {
        max-width: 100%;
        max-height: 360px;
        border-radius: 8px;
        object-fit: contain;
      }
      .preview-caption {
        margin-top: 6px;
        font-size: 0.82rem;
        opacity: 0.75;
      }
      .bin-banner {
        border-left: 6px solid #10B981;
        background: rgba(128, 128, 128, 0.12);
        border-radius: 10px;
        padding: 0.9rem 1.2rem;
        margin: 0.8rem 0;
      }
      .bin-cat {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.8;
      }
      .bin-title {
        font-size: 1.08rem;
        font-weight: 700;
        margin-top: 2px;
      }
    </style>
    <div class="hero-banner">
      <h1>♻️ PilahCerdas</h1>
      <p>Klasifikasi Sampah Rumah Tangga &amp; Panduan Daur Ulang Berbasis CNN MobileNetV2</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def pil_to_base64_html(img: Image.Image, caption: str = "Pratinjau Gambar") -> str:
    """Embed gambar langsung sebagai base64 agar preview tidak pernah error/broken di Streamlit Cloud."""
    buf = io.BytesIO()
    preview = img.copy()
    preview.thumbnail((800, 800))
    preview.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return (
        f'<div class="preview-frame">'
        f'<img src="data:image/jpeg;base64,{b64}" alt="{caption}" />'
        f'<div class="preview-caption">{caption}</div>'
        f'</div>'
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
            "Pastikan file model sudah di-push ke folder `model/` di GitHub."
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

col_left, col_right = st.columns([1, 1], gap="large")
pil_img = None

with col_left:
    with st.container(border=True):
        st.subheader("1. Masukkan Foto Sampah")
        tab_upload, tab_cam = st.tabs(["Unggah File", "Kamera Langsung"])

        with tab_upload:
            uploaded = st.file_uploader(
                "Pilih foto sampah (JPG, PNG, WEBP — Maks. 5 MB)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded is not None:
                if uploaded.size > MAX_FILE_SIZE_MB * 1024 * 1024:
                    st.error("Ukuran file melebihi batas maksimal 5 MB.")
                else:
                    try:
                        pil_img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
                    except (UnidentifiedImageError, OSError):
                        st.error("File rusak atau bukan gambar yang valid.")

        with tab_cam:
            cam_photo = st.camera_input("Arahkan kamera ke objek sampah")
            if cam_photo is not None:
                try:
                    pil_img = ImageOps.exif_transpose(Image.open(cam_photo)).convert("RGB")
                except (UnidentifiedImageError, OSError):
                    st.error("Gagal membaca hasil tangkapan kamera.")

        if pil_img is not None:
            st.markdown(pil_to_base64_html(pil_img, "Pratinjau Gambar"), unsafe_allow_html=True)

with col_right:
    with st.container(border=True):
        st.subheader("2. Hasil Prediksi & Rekomendasi")

        if pil_img is None:
            st.info(
                "Unggah foto atau ambil gambar dari kamera di sebelah kiri untuk melihat "
                "hasil prediksi, tingkat kepercayaan (*confidence*), dan panduan pemilahan."
            )
            st.caption(
                "**Kategori yang didukung:** "
                + " • ".join(v["label_id"] for v in WASTE_GUIDE.values())
            )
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
                    "bin_color": "#64748B",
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
                <div class="bin-banner" style="border-left-color: {guide['bin_color']};">
                  <div class="bin-cat">{guide['category']}</div>
                  <div class="bin-title">{guide['bin_name']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if best_conf < LOW_CONFIDENCE_THRESHOLD:
                st.warning(
                    "Confidence rendah (< 60%): objek mungkin buram, terlalu jauh, "
                    "atau di luar 6 kategori dataset. Coba foto ulang dengan cahaya lebih jelas."
                )

            st.write(guide["impact"])

            st.markdown("**3 Probabilitas Teratas**")
            for idx in top_indices[:3]:
                cname = class_names[int(idx)]
                lbl = WASTE_GUIDE.get(cname, {}).get("label_id", cname.title())
                pct = float(probs[int(idx)])
                st.write(f"{lbl}: **{pct * 100:.1f}%**")
                st.progress(min(max(pct, 0.0), 1.0))

            st.markdown("**Panduan Pembuangan & Daur Ulang**")
            for tip in guide["tips"]:
                st.markdown(f"- {tip}")

st.divider()
st.caption(
    "Dataset: [Garbage Image Dataset (Kaggle)](https://www.kaggle.com/datasets/farzadnekouei/trash-type-image-dataset) "
    "(2.527 citra, 6 kelas) • Model: MobileNetV2 Transfer Learning • Proyek UAS Kecerdasan Buatan, Polinema PSDKU Kediri."
)
