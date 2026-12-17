import base64
import io
import json
import os
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

# Nonaktifkan log verbose TensorFlow sebelum import
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "pilahcerdas_mobilenetv2.keras"
CLASS_NAMES_PATH = APP_DIR / "model" / "class_names.json"

IMG_SIZE = (224, 224)
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
LOW_CONFIDENCE_THRESHOLD = 0.60

# Pemetaan inovasi: label -> info tong sampah & panduan daur ulang praktis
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

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES

_model = None
_class_names = None
_model_error = None


def load_artifacts():
    """Muat model CNN Keras dan daftar kelas sekali saat startup / request pertama."""
    global _model, _class_names, _model_error
    if _model is not None and _class_names is not None:
        return True

    if CLASS_NAMES_PATH.exists():
        try:
            with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
                _class_names = json.load(f)
        except Exception as exc:
            _model_error = f"Gagal membaca class_names.json: {exc}"
            return False
    else:
        _class_names = list(WASTE_GUIDE.keys())

    if not MODEL_PATH.exists():
        _model_error = (
            "File model belum ditemukan di 'model/pilahcerdas_mobilenetv2.keras'. "
            "Jalankan notebook training di Google Colab terlebih dahulu, lalu "
            "simpan file model ke folder model/."
        )
        return False

    try:
        import tensorflow as tf  # lazy import agar startup ringan

        _model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        _model_error = None
        return True
    except Exception as exc:
        _model_error = f"Gagal memuat model TensorFlow: {exc}"
        return False


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_pil_image(img: Image.Image) -> np.ndarray:
    """Konversi RGB, resize ke 224x224, lalu normalisasi MobileNetV2 [-1, 1]."""
    img = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    # Normalisasi identik dengan tf.keras.applications.mobilenet_v2.preprocess_input
    arr = (arr / 127.5) - 1.0
    return np.expand_dims(arr, axis=0)


def read_image_from_request() -> Image.Image:
    """Terima gambar dari unggahan file multipart atau tangkapan kamera base64."""
    if "file" in request.files and request.files["file"].filename:
        file_obj = request.files["file"]
        if not allowed_file(file_obj.filename):
            raise ValueError(
                "Format file tidak didukung. Gunakan JPG, JPEG, PNG, atau WEBP."
            )
        raw_bytes = file_obj.read()
        if not raw_bytes:
            raise ValueError("File gambar kosong.")
        return Image.open(io.BytesIO(raw_bytes))

    # Mode kamera / base64
    camera_data = None
    if request.is_json:
        camera_data = (request.get_json(silent=True) or {}).get("image_base64")
    else:
        camera_data = request.form.get("image_base64")

    if camera_data:
        if "," in camera_data:
            camera_data = camera_data.split(",", 1)[1]
        raw_bytes = base64.b64decode(camera_data)
        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            raise ValueError("Ukuran gambar kamera melebihi batas 5 MB.")
        return Image.open(io.BytesIO(raw_bytes))

    raise ValueError("Silakan unggah foto atau ambil gambar melalui kamera.")


@app.errorhandler(413)
def file_too_large(_err):
    return (
        jsonify(
            {
                "ok": False,
                "error": "Ukuran file terlalu besar. Maksimal 5 MB.",
            }
        ),
        413,
    )


@app.route("/")
def index():
    model_ready = load_artifacts()
    return render_template(
        "index.html",
        model_ready=model_ready,
        model_error=_model_error,
        classes=WASTE_GUIDE,
    )


@app.route("/health")
def health():
    ready = load_artifacts()
    return jsonify(
        {
            "status": "ok",
            "model_loaded": ready,
            "model_path": str(MODEL_PATH.name),
            "classes": _class_names or [],
            "error": _model_error,
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    if not load_artifacts():
        return jsonify({"ok": False, "error": _model_error}), 503

    try:
        pil_img = read_image_from_request()
        pil_img.load()
    except (UnidentifiedImageError, OSError):
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "File rusak atau bukan gambar yang valid.",
                }
            ),
            400,
        )
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "Terjadi kesalahan saat membaca gambar.",
                }
            ),
            400,
        )

    try:
        batch = preprocess_pil_image(pil_img)
        probs = _model.predict(batch, verbose=0)[0]
        top_indices = np.argsort(probs)[::-1]

        best_idx = int(top_indices[0])
        best_class = _class_names[best_idx]
        best_conf = float(probs[best_idx])

        top_3 = []
        for idx in top_indices[:3]:
            cname = _class_names[int(idx)]
            guide = WASTE_GUIDE.get(cname, {})
            top_3.append(
                {
                    "class": cname,
                    "label_id": guide.get("label_id", cname.title()),
                    "confidence": round(float(probs[int(idx)]) * 100, 2),
                }
            )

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

        return jsonify(
            {
                "ok": True,
                "prediction": {
                    "class": best_class,
                    "label_id": guide["label_id"],
                    "confidence": round(best_conf * 100, 2),
                    "low_confidence": best_conf < LOW_CONFIDENCE_THRESHOLD,
                    "bin_name": guide["bin_name"],
                    "bin_color": guide["bin_color"],
                    "category": guide["category"],
                    "impact": guide["impact"],
                    "tips": guide["tips"],
                },
                "top_3": top_3,
            }
        )
    except Exception as exc:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": f"Gagal memproses prediksi model: {exc}",
                }
            ),
            500,
        )


if __name__ == "__main__":
    load_artifacts()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
