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
    layout="centered",
)

st.title("♻️ PilahCerdas")
st.caption("Klasifikasi Sampah Rumah Tangga & Panduan Daur Ulang Berbasis CNN MobileNetV2")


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

st.divider()
st.subheader("1. Masukkan Foto Sampah")

tab_upload, tab_cam = st.tabs(["Unggah File", "Kamera Langsung"])
pil_img = None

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
    st.image(pil_img, caption="Pratinjau Gambar", width=420)

st.divider()
st.subheader("2. Hasil Prediksi & Rekomendasi")

if pil_img is None:
    st.info(
        "Unggah foto atau ambil gambar dari kamera untuk melihat hasil prediksi "
        "dan panduan tempat sampah."
    )
    st.caption(
        "Kategori yang didukung: " + ", ".join(v["label_id"] for v in WASTE_GUIDE.values())
    )
elif model is None:
    st.warning("Model belum tersedia sehingga prediksi belum dapat dijalankan.")
else:
    with st.spinner("Menganalisis gambar..."):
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
            "category": "Lainnya",
            "impact": "-",
            "tips": ["Periksa kembali jenis material sebelum dibuang."],
        },
    )

    col1, col2 = st.columns(2)
    col1.metric("Prediksi Utama", guide["label_id"])
    col2.metric("Confidence", f"{best_conf * 100:.1f}%")

    if guide["category"] == "Daur Ulang":
        st.success(f"**{guide['category']}** — {guide['bin_name']}")
    else:
        st.info(f"**{guide['category']}** — {guide['bin_name']}")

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
    "(2.527 citra, 6 kelas) • Model: MobileNetV2 • UAS Kecerdasan Buatan, Polinema PSDKU Kediri."
)
