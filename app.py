from pathlib import Path
import io
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import signal, stats
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# =========================================================
# PIRvision - prediction + evaluation
# Feature extraction mengikuti notebook GSLC_Signal.
# =========================================================
st.set_page_config(
    page_title="PIRvision | Smart Lighting",
    page_icon="💡",
    layout="wide"
)

st.markdown("""
<style>
.block-container {max-width: 1200px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {
    background: rgba(128,128,128,.08);
    border: 1px solid rgba(128,128,128,.18);
    padding: 14px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

FS = 13.75
N_SAMPLES = 55
ADC_MAX = 16383
BAND = (0.3, 6.0)
BANDS = {
    "Low": (0.25, 1.0),
    "Mid": (1.0, 3.0),
    "High": (3.0, FS / 2 + 1e-9),
}
LABEL_NAME = {0: "Vacancy", 1: "Stationary", 2: "Motion"}
NAME_TO_LABEL = {v.lower(): k for k, v in LABEL_NAME.items()}

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "pir_rf_final.joblib"


@st.cache_resource(show_spinner="Memuat model PIRvision...")
def load_bundle(path):
    return joblib.load(path)


def preprocess_and_extract(raw_values):
    """
    Replikasi PRE 2–7 notebook:
    - perbaikan spike > 1e6
    - flag saturasi ADC sebelum filtering
    - centering per window
    - Butterworth bandpass orde 2, 0.3–6 Hz
    - fitur time-domain dan Welch PSD (Hann)
    """
    x = np.asarray(raw_values, dtype=float).reshape(-1).copy()

    if len(x) != N_SAMPLES:
        raise ValueError(f"Setiap window harus berisi tepat {N_SAMPLES} sampel.")
    if not np.isfinite(x).all():
        raise ValueError("Sinyal mengandung nilai kosong atau non-numerik.")

    # Sama dengan PRE 2 notebook: spike diperbaiki menggunakan tetangga valid.
    for j in np.where(x > 1e6)[0]:
        neighbors = [
            x[k] for k in (j - 1, j + 1)
            if 0 <= k < N_SAMPLES and x[k] < 1e6
        ]
        if not neighbors:
            raise ValueError(
                f"Spike ekstrem pada indeks {j} tidak memiliki tetangga valid."
            )
        x[j] = np.mean(neighbors)

    # Sama dengan PRE 3: flag saturasi dihitung pada sinyal setelah koreksi spike.
    saturated_flag = int(np.any(x == ADC_MAX))

    # Sama dengan PRE 4.
    x_ac = x - np.mean(x)
    sos = signal.butter(2, BAND, btype="bandpass", fs=FS, output="sos")
    x_filt = signal.sosfiltfilt(sos, x_ac)

    # Sama dengan PRE 7: satu baris = satu window.
    X_signal = x_filt.reshape(1, -1)
    n = X_signal.shape[1]

    peak = np.max(np.abs(X_signal), axis=1)
    rms = np.sqrt(np.mean(X_signal**2, axis=1))
    feats = {
        "Peak": peak,
        "RMS": rms,
        "Crest": peak / (rms + 1e-8),
        "Variance": np.var(X_signal, axis=1),
        "Skewness": stats.skew(X_signal, axis=1),
        "Kurtosis": stats.kurtosis(X_signal, axis=1),
        "ZCR": np.sum(
            np.diff(np.signbit(X_signal), axis=1), axis=1
        ) / (n - 1),
    }

    f, psd = signal.welch(
        X_signal, fs=FS, window="hann", nperseg=n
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
    feats["Saturated"] = [saturated_flag]

    return x, x_filt, pd.DataFrame(feats), saturated_flag


def predict_window(raw_values, bundle):
    raw, filtered, feature_frame, saturated = preprocess_and_extract(raw_values)
    required_features = list(bundle["features"])
    missing = [f for f in required_features if f not in feature_frame.columns]
    if missing:
        raise ValueError(
            "Fitur dari notebook tidak cocok dengan model bundle: "
            + ", ".join(missing)
        )
    X = feature_frame.loc[:, required_features]
    pipeline = bundle["pipeline"]
    prediction = int(pipeline.predict(X)[0])
    probabilities = (
        pipeline.predict_proba(X)[0]
        if hasattr(pipeline, "predict_proba") else None
    )
    return raw, filtered, feature_frame, prediction, probabilities, saturated


def parse_ground_truth(uploaded_file, expected_rows):
    """Terima CSV label saja, answer key, atau dataset asli yang memiliki kolom Label."""
    truth_df = pd.read_csv(uploaded_file)
    possible_columns = [
        "Original_Class", "Ground_Truth", "Actual", "Label",
        "Original_Label", "Class", "Target"
    ]
    label_col = next(
        (c for c in possible_columns if c in truth_df.columns), None
    )

    # Jika tidak ada kolom label bernama umum, coba deteksi kolom label tunggal.
    if label_col is None and truth_df.shape[1] == 1:
        label_col = truth_df.columns[0]
    if label_col is None:
        raise ValueError(
            "Kolom label tidak ditemukan. Gunakan salah satu nama: "
            + ", ".join(possible_columns)
        )

    values = truth_df[label_col]
    encoded = []
    for value in values:
        if pd.isna(value):
            raise ValueError("Kolom label memiliki nilai kosong.")
        if isinstance(value, str):
            key = value.strip().lower()
            if key in NAME_TO_LABEL:
                encoded.append(NAME_TO_LABEL[key])
                continue
            try:
                value = float(key)
            except ValueError:
                raise ValueError(f"Label tidak dikenali: {value}")
        numeric = int(value)
        # Label dataset asli: 0=Vacancy, 1=Stationary, 3=Motion.
        # Model menggunakan encoding 0,1,2.
        if numeric == 3:
            numeric = 2
        if numeric not in LABEL_NAME:
            raise ValueError(
                f"Label {value} tidak valid. Gunakan 0, 1, atau 3 "
                "(atau nama kelas Vacancy/Stationary/Motion)."
            )
        encoded.append(numeric)

    if len(encoded) != expected_rows:
        raise ValueError(
            f"Jumlah label ({len(encoded)}) tidak sama dengan jumlah prediksi "
            f"({expected_rows}). Pastikan urutan dan jumlah window sama."
        )
    return np.asarray(encoded, dtype=int), label_col


def make_signal_plot(raw, filtered):
    t = np.arange(N_SAMPLES) / FS
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(t, raw, label="Raw PIR", alpha=0.65)
    ax.plot(t, filtered, label="Filtered (0.3–6 Hz)", linewidth=2)
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Nilai sinyal")
    ax.set_title("Sinyal PIR sebelum dan sesudah filtering")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def lighting_recommendation(label):
    return {
        "Vacancy": ("Lampu OFF", 0, "Ruangan terdeteksi kosong."),
        "Stationary": ("Lampu redup", 35, "Terdeteksi penghuni yang relatif diam."),
        "Motion": ("Lampu ON", 100, "Terdeteksi aktivitas atau pergerakan."),
    }[label]


# ------------------------- PAGE -------------------------
st.title("💡 PIRvision")
st.caption("Spectral Signal Analysis for Adaptive Smart Lighting")
st.write(
    "Klasifikasi kondisi ruangan berdasarkan sinyal PIR untuk rekomendasi "
    "pencahayaan adaptif. Satu window berisi 55 sampel (4 detik, 13.75 Hz)."
)

if not MODEL_PATH.exists():
    st.error(
        f"Model tidak ditemukan: `{MODEL_PATH.relative_to(BASE_DIR)}`. "
        "Pastikan `pir_rf_final.joblib` berada di folder `models/`."
    )
    st.stop()

try:
    bundle = load_bundle(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Model gagal dimuat: {type(exc).__name__}: {exc}")
    st.stop()

st.success("Model PIRvision berhasil dimuat.")
st.caption(
    f"Model menggunakan {len(bundle['features'])} fitur: "
    + ", ".join(bundle["features"])
)

# Simpan prediksi dalam session state agar upload label tidak mengulang prediksi.
if "pir_predictions" not in st.session_state:
    st.session_state.pir_predictions = None
if "pir_prediction_file_name" not in st.session_state:
    st.session_state.pir_prediction_file_name = None

st.header("Tahap 1 — Prediction")
st.write(
    "Upload CSV berisi kolom `PIR_1` sampai `PIR_55`. "
    "Setiap baris adalah satu window sinyal. Hasil prediksi akan mengikuti "
    "urutan baris pada file."
)

signal_file = st.file_uploader(
    "Upload CSV sinyal PIR", type=["csv"], key="signal_csv_upload"
)

if signal_file is not None:
    try:
        signal_df = pd.read_csv(signal_file)
        required_cols = [f"PIR_{i}" for i in range(1, N_SAMPLES + 1)]
        missing_cols = [c for c in required_cols if c not in signal_df.columns]

        if missing_cols:
            st.error(
                "Kolom sinyal belum lengkap: " + ", ".join(missing_cols)
            )
        elif signal_df.empty:
            st.error("CSV tidak memiliki baris data.")
        else:
            st.info(
                f"File: {signal_file.name} · "
                f"{len(signal_df):,} window terdeteksi."
            )
            if st.button(
                "Jalankan prediksi",
                type="primary",
                use_container_width=True,
                key="run_prediction"
            ):
                results = []
                progress = st.progress(0)
                status = st.empty()
                try:
                    for row_idx, (_, row) in enumerate(signal_df.iterrows()):
                        _, _, _, pred, proba, saturated = predict_window(
                            row[required_cols].to_numpy(), bundle
                        )
                        result = {
                            "Window": row_idx + 1,
                            "Prediction_ID": pred,
                            "Prediction": LABEL_NAME[pred],
                            "Saturated": saturated,
                        }
                        if proba is not None:
                            for class_id, prob in zip(
                                bundle["pipeline"].classes_, proba
                            ):
                                result[f"Probability_{LABEL_NAME[int(class_id)]}"] = float(prob)
                        results.append(result)
                        progress.progress((row_idx + 1) / len(signal_df))
                    st.session_state.pir_predictions = pd.DataFrame(results)
                    st.session_state.pir_prediction_file_name = signal_file.name
                    status.success("Prediksi selesai.")
                except Exception as exc:
                    st.session_state.pir_predictions = None
                    status.empty()
                    st.error(
                        f"Prediksi gagal pada window {len(results) + 1}: "
                        f"{type(exc).__name__}: {exc}"
                    )
    except Exception as exc:
        st.error(f"CSV gagal dibaca: {type(exc).__name__}: {exc}")

predictions = st.session_state.pir_predictions
if predictions is not None:
    st.subheader("Hasil prediksi")
    counts = (
        predictions["Prediction"]
        .value_counts()
        .reindex(["Vacancy", "Stationary", "Motion"], fill_value=0)
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total window", f"{len(predictions):,}")
    m2.metric("Vacancy", int(counts["Vacancy"]))
    m3.metric("Stationary", int(counts["Stationary"]))
    m4.metric("Motion", int(counts["Motion"]))

    st.dataframe(
        predictions.drop(columns=["Prediction_ID"]),
        use_container_width=True,
        hide_index=True
    )
    st.bar_chart(counts)
    st.download_button(
        "Download hasil prediksi",
        predictions.to_csv(index=False).encode("utf-8"),
        file_name="pirvision_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.divider()
    st.header("Tahap 2 — Evaluation")
    st.write(
        "Setelah prediksi selesai, upload CSV label asli yang urutannya sama "
        "dengan CSV sinyal. Kamu bisa menggunakan file answer key (`Original_Class`) "
        "atau dataset asli (`Label`). Label dataset asli 0, 1, 3 akan dipetakan "
        "menjadi 0, 1, 2 sesuai encoding model."
    )
    truth_file = st.file_uploader(
        "Upload CSV ground truth / label asli",
        type=["csv"],
        key="ground_truth_upload"
    )

    if truth_file is not None:
        try:
            y_true, used_label_col = parse_ground_truth(
                truth_file, len(predictions)
            )
            y_pred = predictions["Prediction_ID"].to_numpy()
            st.caption(
                f"Kolom label: `{used_label_col}` · "
                f"{len(y_true):,} label berhasil dibaca."
            )

            if st.button(
                "Hitung hasil evaluasi",
                type="primary",
                use_container_width=True,
                key="run_evaluation"
            ):
                labels = [0, 1, 2]
                target_names = [LABEL_NAME[i] for i in labels]
                acc = accuracy_score(y_true, y_pred)
                prec = precision_score(
                    y_true, y_pred, labels=labels,
                    average="macro", zero_division=0
                )
                rec = recall_score(
                    y_true, y_pred, labels=labels,
                    average="macro", zero_division=0
                )
                f1 = f1_score(
                    y_true, y_pred, labels=labels,
                    average="macro", zero_division=0
                )

                st.subheader("Evaluation Metrics")
                a, b, c, d = st.columns(4)
                a.metric("Accuracy", f"{acc:.2%}")
                b.metric("Precision (Macro)", f"{prec:.2%}")
                c.metric("Recall (Macro)", f"{rec:.2%}")
                d.metric("F1-Score (Macro)", f"{f1:.2%}")

                cm = confusion_matrix(y_true, y_pred, labels=labels)
                cm_df = pd.DataFrame(
                    cm, index=[f"Actual {n}" for n in target_names],
                    columns=[f"Predicted {n}" for n in target_names]
                )
                st.subheader("Confusion Matrix")
                st.dataframe(cm_df, use_container_width=True)

                fig, ax = plt.subplots(figsize=(6.5, 5))
                im = ax.imshow(cm, interpolation="nearest")
                ax.set_title("Confusion Matrix")
                ax.set_xlabel("Predicted label")
                ax.set_ylabel("Actual label")
                ax.set_xticks(range(3), target_names, rotation=20)
                ax.set_yticks(range(3), target_names)
                for i in range(3):
                    for j in range(3):
                        ax.text(j, i, str(cm[i, j]), ha="center", va="center")
                fig.colorbar(im, ax=ax)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                report = classification_report(
                    y_true, y_pred, labels=labels,
                    target_names=target_names,
                    output_dict=True, zero_division=0
                )
                report_df = pd.DataFrame(report).T
                st.subheader("Classification Report")
                st.dataframe(report_df.round(4), use_container_width=True)

                comparison = predictions.copy()
                comparison["Actual_ID"] = y_true
                comparison["Actual"] = [LABEL_NAME[int(v)] for v in y_true]
                comparison["Correct"] = (
                    comparison["Prediction_ID"] == comparison["Actual_ID"]
                )
                comparison["Result"] = np.where(
                    comparison["Correct"], "Correct", "Incorrect"
                )
                st.subheader("Perbandingan Prediksi dan Label Asli")
                st.dataframe(
                    comparison.drop(columns=["Prediction_ID", "Actual_ID"]),
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    "Download hasil evaluasi",
                    comparison.to_csv(index=False).encode("utf-8"),
                    file_name="pirvision_evaluation.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                st.caption(
                    "Catatan: metrik ini mengukur kecocokan terhadap ground truth "
                    "yang diunggah. Pastikan data evaluasi tidak merupakan data "
                    "training jika ingin mengukur generalisasi model."
                )
        except Exception as exc:
            st.error(f"Ground truth tidak dapat diproses: {type(exc).__name__}: {exc}")

st.divider()
st.caption(
    "PIRvision · Random Forest · 55 samples/window · 13.75 Hz. "
    "Rekomendasi brightness merupakan simulasi dan belum mengendalikan "
    "ESP32 atau LED secara langsung."
)
