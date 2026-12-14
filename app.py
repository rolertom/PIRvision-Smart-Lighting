from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import signal, stats

# ---------------------------------------------------------
# PIRvision - simplified prediction-only Streamlit app
# ---------------------------------------------------------
st.set_page_config(
    page_title="PIRvision | Smart Lighting",
    page_icon="💡",
    layout="centered",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1050px; padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        background: rgba(128,128,128,.08);
        border: 1px solid rgba(128,128,128,.18);
        padding: 14px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FS = 13.75
N = 55
ADC_MAX = 16383
BANDS = {
    "Low": (0.25, 1.0),
    "Mid": (1.0, 3.0),
    "High": (3.0, FS / 2 + 1e-9),
}
LABELS = {0: "Vacancy", 1: "Stationary", 2: "Motion"}

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "pir_rf_final.joblib"


@st.cache_resource(show_spinner="Memuat model PIRvision...")
def load_bundle(model_path: str):
    return joblib.load(model_path)


def clean_and_filter(raw):
    x = np.asarray(raw, dtype=float).reshape(-1).copy()

    if len(x) != N:
        raise ValueError(f"Setiap window harus berisi tepat {N} sampel PIR.")
    if not np.isfinite(x).all():
        raise ValueError("Sinyal mengandung nilai kosong atau non-numerik.")

    # Perbaikan spike ekstrem sesuai preprocessing notebook.
    for j in np.where(x > 1e6)[0]:
        neighbors = [
            x[k] for k in (j - 1, j + 1)
            if 0 <= k < N and x[k] < 1e6
        ]
        if not neighbors:
            raise ValueError(
                "Spike ekstrem tidak dapat diperbaiki karena tidak ada tetangga valid."
            )
        x[j] = float(np.mean(neighbors))

    saturated = int(np.any(x == ADC_MAX))
    x_ac = x - np.mean(x)

    sos = signal.butter(
        2, (0.3, 6.0), btype="bandpass", fs=FS, output="sos"
    )
    filtered = signal.sosfiltfilt(sos, x_ac)
    return x, filtered, saturated


def extract_features(filtered, saturated):
    x = np.asarray(filtered, dtype=float).reshape(1, -1)

    peak = np.max(np.abs(x), axis=1)
    rms = np.sqrt(np.mean(x ** 2, axis=1))

    feats = {
        "Peak": peak,
        "RMS": rms,
        "Crest": peak / (rms + 1e-8),
        "Variance": np.var(x, axis=1),
        "Skewness": stats.skew(x, axis=1),
        "Kurtosis": stats.kurtosis(x, axis=1),
        "ZCR": np.sum(np.diff(np.signbit(x), axis=1), axis=1) / (N - 1),
    }

    f, psd = signal.welch(
        x, fs=FS, window="hann", nperseg=N, axis=1
    )
    total = np.sum(psd, axis=1) + 1e-12
    psd_norm = psd / total[:, None]

    for name, (lo, hi) in BANDS.items():
        mask = (f >= lo) & (f < hi)
        feats[f"LogBP_{name}"] = np.log10(
            np.sum(psd[:, mask], axis=1) + 1e-12
        )
        feats[f"Ratio_{name}"] = np.sum(psd_norm[:, mask], axis=1)

    feats["Log_Total_Power"] = np.log10(total)
    feats["Spectral_Centroid"] = np.sum(psd_norm * f, axis=1)
    feats["Dominant_Freq"] = f[
        np.argmax(psd[:, 1:], axis=1) + 1
    ]
    feats["Spectral_Entropy"] = -np.sum(
        psd_norm * np.log2(psd_norm + 1e-12), axis=1
    )
    feats["Saturated"] = [saturated]

    return pd.DataFrame(feats)


def predict_window(raw, bundle):
    original, filtered, saturated = clean_and_filter(raw)
    feature_frame = extract_features(filtered, saturated)

    required_features = bundle["features"]
    missing = [
        name for name in required_features
        if name not in feature_frame.columns
    ]
    if missing:
        raise ValueError(
            "Fitur yang dibutuhkan model tidak tersedia: "
            + ", ".join(missing)
        )

    # Urutan fitur harus sama persis dengan urutan saat training.
    X = feature_frame.loc[:, required_features]
    pipeline = bundle["pipeline"]

    prediction = int(pipeline.predict(X)[0])
    probabilities = (
        pipeline.predict_proba(X)[0]
        if hasattr(pipeline, "predict_proba")
        else None
    )

    return original, filtered, feature_frame, prediction, probabilities, saturated


def parse_signal_text(text):
    # Mendukung pemisah koma, titik koma, spasi, dan baris baru.
    parts = [p for p in re.split(r"[,;\s]+", text.strip()) if p]
    try:
        values = np.asarray([float(p) for p in parts], dtype=float)
    except ValueError as exc:
        raise ValueError(
            "Input berisi karakter selain angka atau pemisah yang didukung."
        ) from exc
    return values


def plot_signal(raw, filtered):
    time_axis = np.arange(N) / FS
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(time_axis, raw, label="Raw PIR", alpha=0.65)
    ax.plot(time_axis, filtered, label="Filtered (0.3–6 Hz)", linewidth=2)
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Nilai sinyal")
    ax.set_title("Sinyal PIR sebelum dan sesudah filtering")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def lighting_recommendation(label):
    recommendations = {
        "Vacancy": ("Lampu OFF", 0, "Ruangan terdeteksi kosong."),
        "Stationary": ("Lampu redup", 35, "Terdeteksi penghuni yang relatif diam."),
        "Motion": ("Lampu ON", 100, "Terdeteksi aktivitas atau pergerakan."),
    }
    return recommendations[label]


# ------------------------- UI -------------------------
st.title("💡 PIRvision")
st.caption("Spectral Signal Analysis for Adaptive Smart Lighting")
st.write(
    "Klasifikasi kondisi ruangan berdasarkan sinyal PIR. "
    "Setiap window harus berisi 55 sampel (4 detik, 13.75 Hz)."
)

bundle = None
model_error = None

if not MODEL_PATH.exists():
    model_error = (
        f"File model tidak ditemukan: `{MODEL_PATH.relative_to(BASE_DIR)}`. "
        "Pastikan pir_rf_final.joblib berada di folder models."
    )
else:
    try:
        bundle = load_bundle(str(MODEL_PATH))
    except Exception as exc:
        model_error = (
            f"{type(exc).__name__}: {exc}"
        )

if model_error:
    st.error("Model belum berhasil dimuat.")
    with st.expander("Detail error model"):
        st.code(model_error)
        st.caption(
            "Periksa kesesuaian versi Python, NumPy, SciPy, scikit-learn, "
            "imbalanced-learn, dan Joblib dengan environment saat model dilatih."
        )
else:
    st.success("Model PIRvision berhasil dimuat.")

st.subheader("Input sinyal PIR")
input_tab, batch_tab = st.tabs(["Satu window", "CSV batch"])

with input_tab:
    raw_text = st.text_area(
        "Masukkan tepat 55 nilai PIR",
        placeholder="Contoh: 10300, 10280, 10410, ...",
        height=120,
        help="Pisahkan nilai menggunakan koma, titik koma, spasi, atau baris baru.",
    )

    if st.button(
        "Analisis sinyal",
        type="primary",
        use_container_width=True,
        disabled=(bundle is None),
    ):
        try:
            values = parse_signal_text(raw_text)
            if len(values) != N:
                st.error(
                    f"Jumlah sampel terbaca {len(values)}. "
                    f"Masukkan tepat {N} sampel."
                )
            else:
                raw, filtered, features, pred, proba, saturated = predict_window(
                    values, bundle
                )
                label = LABELS.get(pred, str(pred))
                action, brightness, explanation = lighting_recommendation(label)

                st.divider()
                st.subheader("Hasil prediksi")
                c1, c2, c3 = st.columns(3)
                c1.metric("Kondisi ruangan", label)
                c2.metric("Rekomendasi lampu", action)
                c3.metric("Brightness simulasi", f"{brightness}%")
                st.progress(brightness)
                st.caption(explanation)

                if saturated:
                    st.warning("Sinyal mencapai batas ADC 16383 (saturasi terdeteksi).")

                st.subheader("Visualisasi sinyal")
                plot_signal(raw, filtered)

                if proba is not None:
                    st.subheader("Probabilitas prediksi")
                    probability_df = pd.DataFrame({
                        "Kelas": [
                            LABELS.get(int(c), str(c))
                            for c in bundle["pipeline"].classes_
                        ],
                        "Probabilitas": proba,
                    }).set_index("Kelas")
                    st.bar_chart(probability_df)

                with st.expander("Lihat 15 fitur yang digunakan model"):
                    st.dataframe(
                        features.loc[:, bundle["features"]].T.rename(
                            columns={0: "Nilai"}
                        ),
                        use_container_width=True,
                    )

        except Exception as exc:
            st.error(f"Prediksi gagal: {type(exc).__name__}: {exc}")

with batch_tab:
    st.write(
        "Upload CSV dengan kolom `PIR_1` sampai `PIR_55`. "
        "Setiap baris mewakili satu window sinyal."
    )
    uploaded_csv = st.file_uploader(
        "Pilih file CSV", type=["csv"], key="pir_batch_upload"
    )

    if uploaded_csv is not None:
        try:
            data = pd.read_csv(uploaded_csv)
            required_columns = [f"PIR_{i}" for i in range(1, 56)]
            missing_columns = [
                col for col in required_columns if col not in data.columns
            ]

            if missing_columns:
                st.error(
                    "Kolom CSV belum lengkap: " + ", ".join(missing_columns)
                )
            elif bundle is not None and st.button(
                "Prediksi seluruh window",
                type="primary",
                use_container_width=True,
                key="run_batch_prediction",
            ):
                results = []
                progress = st.progress(0)

                for index, row in data.iterrows():
                    _, _, _, pred, _, saturated = predict_window(
                        row[required_columns].to_numpy(), bundle
                    )
                    results.append({
                        "Window": index + 1,
                        "Prediction": LABELS.get(pred, str(pred)),
                        "Saturated": saturated,
                    })
                    progress.progress((index + 1) / max(len(data), 1))

                result_df = pd.DataFrame(results)
                st.subheader("Hasil prediksi batch")
                st.dataframe(result_df, use_container_width=True)
                st.bar_chart(result_df["Prediction"].value_counts())

                st.download_button(
                    "Download hasil prediksi",
                    result_df.to_csv(index=False).encode("utf-8"),
                    file_name="pirvision_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as exc:
            st.error(f"CSV gagal diproses: {type(exc).__name__}: {exc}")

st.divider()
st.caption(
    "PIRvision · Random Forest (279 trees) · "
    "Output brightness merupakan rekomendasi simulasi, "
    "belum mengendalikan ESP32 atau LED secara langsung."
)
