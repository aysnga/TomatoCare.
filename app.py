import os
import streamlit as st
import numpy as np
from PIL import Image
from ultralytics import YOLO

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="TomatoCare | Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CSS DESIGN
# ==========================================

st.markdown("""
<style>

/* Background utama */
.stApp {
    background-color: #F7F8F4;
    color: #293B32;
}

/* Menghilangkan menu bawaan */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #203D30;
}

[data-testid="stSidebar"] * {
    color: #F5F7F1 !important;
}

/* Judul */
.main-title {
    font-size: 35px;
    font-weight: 750;
    color: #234B38;
    margin-bottom: 5px;
}

.subtitle {
    color: #718276;
    font-size: 15px;
    margin-bottom: 25px;
}

/* Header */
.section-title {
    color: #234B38;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
}

/* Kartu statistik */
.stat-card {
    background-color: #FFFFFF;
    border: 1px solid #E4EAE2;
    border-radius: 15px;
    padding: 22px;
    box-shadow: 0 3px 12px rgba(35,75,56,0.04);
    min-height: 125px;
}

.stat-label {
    color: #7C8C80;
    font-size: 13px;
    margin-bottom: 10px;
}

.stat-value {
    color: #234B38;
    font-size: 29px;
    font-weight: 750;
}

.stat-note {
    color: #8B998F;
    font-size: 12px;
}

/* Banner */
.hero {
    background: linear-gradient(120deg, #234B38, #557B62);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin: 15px 0 25px 0;
}

.hero h2 {
    color: white;
    font-size: 29px;
    margin-bottom: 10px;
}

.hero p {
    color: #E4EEE5;
    font-size: 14px;
}

/* Kotak informasi */
.info-card {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #E4EAE2;
    margin-bottom: 12px;
}

.info-card h4 {
    color: #234B38;
}

.info-card p {
    color: #718276;
    font-size: 14px;
}

/* Tombol */
.stButton > button {
    background-color: #315B43;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #23432F;
    color: white;
    border: none;
}

/* ============================= */
/* UPLOAD GAMBAR TOMATOCARE       */
/* ============================= */

[data-testid="stFileUploader"] {
    background-color: #F1F5EF !important;
    border: 1.5px dashed #A8BBAA !important;
    border-radius: 13px !important;
    padding: 15px !important;
}

[data-testid="stFileUploaderDropzone"] {
    background-color: #F1F5EF !important;
    border: none !important;
    border-radius: 13px !important;
}

[data-testid="stFileUploaderDropzone"] * {
    color: #203D30 !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background-color: #315B43 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
}

/* ============================= */
/* LABEL UPLOAD DAN KAMERA       */
/* ============================= */

[data-testid="stWidgetLabel"] p {
    color: #203D30 !important;
    font-weight: 600 !important;
}

/* ============================= */
/* KAMERA LANGSUNG               */
/* ============================= */

[data-testid="stCameraInput"] {
    background-color: #F1F5EF !important;
    border: 1.5px solid #A8BBAA !important;
    border-radius: 13px !important;
    padding: 10px !important;
}

/* ============================= */
/* TOMBOL KAMERA                 */
/* ============================= */

[data-testid="stCameraInput"] button {
    background-color: #315B43 !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
}

/* Divider */
hr {
    border-color: #E3E9E1;
}

/* Footer */
.custom-footer {
    text-align: center;
    color: #91A095;
    font-size: 12px;
    padding: 25px;
}

/* ============================= */
/* PERBAIKAN TEKS PILIHAN GAMBAR  */
/* ============================= */

[data-testid="stRadio"] label {
    opacity: 1 !important;
    color: #203D30 !important;
}

[data-testid="stRadio"] label p,
[data-testid="stRadio"] label div,
[data-testid="stRadio"] label span {
    color: #203D30 !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}

/* Memperjelas teks pilihan */
[data-testid="stRadio"] [role="radiogroup"] {
    gap: 20px !important;
}

/* Warna tombol upload */
[data-testid="stFileUploader"] button {
    background-color: #315B43 !important;
    color: white !important;
}

/* Memperjelas tulisan area upload */
[data-testid="stFileUploaderDropzone"] p {
    color: #203D30 !important;
    opacity: 1 !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MEMUAT MODEL YOLOv8
# ==========================================

@st.cache_resource
def load_model():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH}")

    return YOLO(MODEL_PATH)

try:
    model = load_model()
    model_ready = True
except Exception as e:
    model_ready = False
    st.error(f"Model gagal dimuat: {e}")
# ==========================================
# SIDEBAR NAVIGASI
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:20px 5px;">
        <div style="font-size:43px;">🌿</div>
        <h2 style="color:white; margin-bottom:0;">
            TomatoCare
        </h2>
        <p style="font-size:12px; color:#C4D7C9;">
            Smart Plant Disease Detection
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    halaman = st.radio(
        "MENU UTAMA",
        [
            "Dashboard",
            "Deteksi Penyakit",
            "Informasi Penyakit",
            "Tentang Aplikasi"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("""
    <div style="text-align:center; padding:15px 5px;">
        <p style="font-size:12px; color:#D4E1D5;">
            Powered by
        </p>
        <h4 style="color:white;">YOLOv8</h4>
        <p style="font-size:11px; color:#C4D7C9;">
            Tomato Disease Detection
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# DATA KELAS PENYAKIT
# ==========================================

daftar_penyakit = {
    "yellow_leaf_curl": {
        "nama": "Yellow Leaf Curl",
        "deskripsi": "Penyakit yang berkaitan dengan virus keriting kuning pada daun tomat."
    },
    "target_spot": {
        "nama": "Target Spot",
        "deskripsi": "Penyakit daun yang ditandai dengan bercak berbentuk lingkaran."
    },
    "mosaic_virus": {
        "nama": "Mosaic Virus",
        "deskripsi": "Infeksi virus yang dapat menyebabkan pola warna seperti mosaik pada daun."
    },
    "late_blight": {
        "nama": "Late Blight",
        "deskripsi": "Penyakit busuk daun yang dapat menyebabkan kerusakan jaringan tanaman."
    },
    "early_blight": {
        "nama": "Early Blight",
        "deskripsi": "Penyakit bercak daun yang sering memperlihatkan pola melingkar."
    },
    "septoria_spot": {
        "nama": "Septoria Spot",
        "deskripsi": "Penyakit bercak daun yang berhubungan dengan infeksi jamur Septoria."
    },
    "bacterial_spot": {
        "nama": "Bacterial Spot",
        "deskripsi": "Penyakit akibat bakteri yang menimbulkan bercak pada daun."
    },
    "healthy": {
        "nama": "Healthy",
        "deskripsi": "Daun terdeteksi dalam kategori sehat berdasarkan model."
    },
    "leaf_mold": {
        "nama": "Leaf Mold",
        "deskripsi": "Penyakit jamur pada daun yang dapat menimbulkan perubahan warna."
    },
    "spotted_spider_mites": {
        "nama": "Spotted Spider Mites",
        "deskripsi": "Gangguan daun yang berkaitan dengan serangan tungau."
    }
}


# ==========================================
# HALAMAN DASHBOARD
# ==========================================

if halaman == "Dashboard":

    st.markdown(
        '<div class="main-title">Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Ringkasan sistem deteksi penyakit daun tomat.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <h2>Welcome to TomatoCare 🌿</h2>
        <p>
        Sistem deteksi penyakit daun tomat menggunakan teknologi
        Artificial Intelligence dengan algoritma YOLOv8.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    statistik = [
        ("Jenis Kelas", "10", "Kategori deteksi"),
        ("Data Training", "701", "Gambar training"),
        ("Precision", "95.54%", "Hasil pengujian"),
        ("mAP50", "99.35%", "Hasil pengujian")
    ]

    for col, data in zip(
        [col1, col2, col3, col4],
        statistik
    ):
        with col:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">{data[0]}</div>
                <div class="stat-value">{data[1]}</div>
                <div class="stat-note">{data[2]}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Tentang Sistem</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>🌱 Deteksi Otomatis</h4>
            <p>
            Sistem dapat mengenali kategori penyakit daun tomat
            berdasarkan gambar yang diunggah pengguna.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>🎯 Teknologi YOLOv8</h4>
            <p>
            Menggunakan model object detection untuk
            mengenali objek dan menampilkan bounding box.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="custom-footer">
        TomatoCare © 2026 | Smart Tomato Disease Detection
    </div>
    """, unsafe_allow_html=True)



# ==========================================
# HALAMAN DETEKSI PENYAKIT
# ==========================================

elif halaman == "Deteksi Penyakit":

    st.markdown(
        '<div class="main-title">Deteksi Penyakit Daun</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Unggah gambar atau ambil foto langsung untuk mengetahui kategori daun tomat.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h4>📷 Image Detection</h4>
        <p>
        Pilih gambar dari perangkat atau gunakan kamera secara langsung.
        Sistem akan menganalisis gambar menggunakan model YOLOv8.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # PILIH SUMBER GAMBAR
    pilihan = st.radio(
        "Pilih sumber gambar:",
        ["📁 Upload Gambar", "📸 Ambil Foto"],
        horizontal=True,
        key="pilihan_sumber"
    )

    uploaded_file = None
    camera_file = None

    if pilihan == "📁 Upload Gambar":

        uploaded_file = st.file_uploader(
            "Pilih gambar daun tomat",
            type=["jpg", "jpeg", "png"],
            key="tomato_upload"
        )

        image_file = uploaded_file

    else:

        camera_file = st.camera_input(
            "Ambil foto daun tomat",
            key="tomato_camera"
        )

        image_file = camera_file

    # PROSES GAMBAR
    if image_file is not None:

        image_asli = Image.open(image_file)
        image_format = image_asli.format or "JPG"
        image = image_asli.convert("RGB")

        st.markdown("### Preview Gambar")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Gambar asli",
                use_container_width=True
            )

        with col2:

            st.markdown("""
            <div class="info-card">
                <h4>Informasi Gambar</h4>
                <p>
                Sumber: {} 
                <br>Format: {}
                <br>Ukuran: {} × {} piksel
                </p>
            </div>
            """.format(
                "Kamera langsung" if camera_file is not None else "Upload",
                image_format,
                image.width,
                image.height
            ), unsafe_allow_html=True)

        if st.button("🔍 Mulai Deteksi", use_container_width=True):

            if model_ready:

                with st.spinner("Sedang menganalisis gambar..."):

                    hasil = model.predict(
                        source=image,
                        conf=0.25,
                        verbose=False
                    )

                    result = hasil[0]

                st.markdown("---")

                st.markdown(
                    '<div class="section-title">Hasil Deteksi</div>',
                    unsafe_allow_html=True
                )

                gambar_hasil = result.plot()[:, :, ::-1]

                st.image(
                    gambar_hasil,
                    caption="Visualisasi hasil deteksi YOLOv8",
                    use_container_width=True
                )

                if result.boxes is not None and len(result.boxes) > 0:

                    st.markdown("### Informasi Prediksi")

                    for box in result.boxes:

                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        nama_kelas = model.names[class_id]

                        info = daftar_penyakit.get(
                            nama_kelas,
                            {
                                "nama": nama_kelas,
                                "deskripsi": "Kategori hasil deteksi model."
                            }
                        )

                        st.markdown(f"""
                        <div class="info-card">
                            <h4>🌿 {info['nama']}</h4>
                            <p>{info['deskripsi']}</p>
                            <h3 style="color:#315B43;">
                                Confidence: {confidence * 100:.2f}%
                            </h3>
                        </div>
                        """, unsafe_allow_html=True)

                else:

                    st.warning(
                        "Tidak ditemukan objek dengan confidence "
                        "minimal 25%."
                    )

            else:

                st.error("Model belum berhasil dimuat.")

# ==========================================
# HALAMAN INFORMASI PENYAKIT
# ==========================================

elif halaman == "Informasi Penyakit":

    st.markdown(
        '<div class="main-title">Informasi Penyakit</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Mengenal kategori yang digunakan dalam model YOLOv8.</div>',
        unsafe_allow_html=True
    )

    for kode, info in daftar_penyakit.items():

        with st.expander(info["nama"]):
            st.write(info["deskripsi"])
            st.caption(f"Label dataset: {kode}")


# ==========================================
# HALAMAN TENTANG APLIKASI
# ==========================================

elif halaman == "Tentang Aplikasi":

    st.markdown(
        '<div class="main-title">Tentang Aplikasi</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Informasi mengenai sistem TomatoCare.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h3 style="color:#234B38;">TomatoCare</h3>
        <p>
        TomatoCare merupakan aplikasi deteksi penyakit daun tomat
        berbasis web yang memanfaatkan algoritma YOLOv8.
        Aplikasi ini digunakan untuk mengenali kategori penyakit
        berdasarkan gambar daun tomat.
        </p>
    </div>

    <div class="info-card">
        <h4>Teknologi yang Digunakan</h4>
        <p>
        • Python<br>
        • YOLOv8 (Ultralytics)<br>
        • Streamlit<br>
        • Google Colab
        </p>
    </div>

    <div class="info-card">
        <h4>Evaluasi Model</h4>
        <p>
        Precision: 95.54%<br>
        Recall: 91.35%<br>
        mAP50: 99.35%<br>
        mAP50-95: 85.23%
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="custom-footer">
        TomatoCare © 2026
        <br>AI-Based Tomato Disease Detection
    </div>
    """, unsafe_allow_html=True)
