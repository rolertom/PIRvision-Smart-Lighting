import os
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import signal, stats

st.set_page_config(page_title="PIRvision | Smart Lighting", page_icon="💡", layout="wide")

st.markdown("""
<style>
.main {background-color:#f7f9fc;}
[data-testid="stMetric"] {background:#ffffff;padding:14px;border-radius:12px;border:1px solid #e8edf4;}
.block-container {padding-top:1.5rem;}
</style>
""", unsafe_allow_html=True)

FS = 13.75
N = 55
ADC_MAX = 16383
BANDS = {"Low": (0.25, 1.0), "Mid": (1.0, 3.0), "High": (3.0, FS / 2 + 1e-9)}
LABELS = {0: "Vacancy", 1: "Stationary", 2: "Motion"}
LABEL_COLORS = {"Vacancy": "#257de0", "Stationary": "#f47230", "Motion": "#00b894"}
MODEL_PATH = os.path.join("models", "pir_rf_final.joblib")

@st.cache_resource
def load_bundle(path):
    return joblib.load(path)

def clean_and_filter(raw):
    x = np.asarray(raw, dtype=float).reshape(-1).copy()
    if len(x) != N:
        raise ValueError(f"Setiap window harus berisi tepat {N} sampel PIR.")
    if not np.isfinite(x).all():
        raise ValueError("Sinyal mengandung nilai kosong atau non-numerik.")
    # Replicate notebook: repair impossible single-sample spikes (>1e6)
    for j in np.where(x > 1e6)[0]:
        neighbors = [x[k] for k in (j-1, j+1) if 0 <= k < N and x[k] < 1e6]
        if not neighbors:
            raise ValueError("Spike ekstrem tidak dapat diperbaiki karena tidak ada tetangga valid.")
        x[j] = float(np.mean(neighbors))
    saturated = int(np.any(x == ADC_MAX))
    x_ac = x - np.mean(x)
    sos = signal.butter(2, (0.3, 6.0), btype="bandpass", fs=FS, output="sos")
    filtered = signal.sosfiltfilt(sos, x_ac)
    return x, filtered, saturated

def extract_features(filtered, saturated):
    x = np.asarray(filtered, dtype=float).reshape(1, -1)
    peak = np.max(np.abs(x), axis=1)
    rms = np.sqrt(np.mean(x**2, axis=1))
    feats = {
        "Peak": peak,
        "RMS": rms,
        "Crest": peak / (rms + 1e-8),
        "Variance": np.var(x, axis=1),
        "Skewness": stats.skew(x, axis=1),
        "Kurtosis": stats.kurtosis(x, axis=1),
        "ZCR": np.sum(np.diff(np.signbit(x), axis=1), axis=1) / (N - 1),
    }
    f, psd = signal.welch(x, fs=FS, window="hann", nperseg=N, axis=1)
    total = np.sum(psd, axis=1) + 1e-12
    psd_norm = psd / total[:, None]
    for name, (lo, hi) in BANDS.items():
        mask = (f >= lo) & (f < hi)
        feats[f"LogBP_{name}"] = np.log10(np.sum(psd[:, mask], axis=1) + 1e-12)
        feats[f"Ratio_{name}"] = np.sum(psd_norm[:, mask], axis=1)
    feats["Log_Total_Power"] = np.log10(total)
    feats["Spectral_Centroid"] = np.sum(psd_norm * f, axis=1)
    feats["Dominant_Freq"] = f[np.argmax(psd[:, 1:], axis=1) + 1]
    feats["Spectral_Entropy"] = -np.sum(psd_norm * np.log2(psd_norm + 1e-12), axis=1)
    feats["Saturated"] = [saturated]
    return pd.DataFrame(feats)

def predict_window(raw, bundle):
    original, filtered, saturated = clean_and_filter(raw)
    feat = extract_features(filtered, saturated)
    required = bundle["features"]
    missing = [c for c in required if c not in feat.columns]
    if missing:
        raise ValueError("Fitur model tidak tersedia: " + ", ".join(missing))
    X = feat[required]
    pipe = bundle["pipeline"]
    pred = int(pipe.predict(X)[0])
    proba = None
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(X)[0]
    return original, filtered, feat, pred, proba, saturated

def show_signal_plot(raw, filtered):
    t = np.arange(N) / FS
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(t, raw, label="Raw PIR", alpha=.55)
    ax.plot(t, filtered, label="Filtered (0.3–6 Hz)", linewidth=2)
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Nilai sinyal")
    ax.set_title("Perbandingan sinyal mentah dan hasil filtering")
    ax.grid(alpha=.2)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

def light_recommendation(label):
    return {
        "Vacancy": ("Lampu OFF", 0, "Ruangan terdeteksi kosong."),
        "Stationary": ("Lampu redup", 35, "Ada penghuni yang relatif diam."),
        "Motion": ("Lampu ON", 100, "Terdeteksi aktivitas atau pergerakan.")
    }[label]

st.title("💡 PIRvision")
st.caption("Spectral Signal Analysis for Adaptive Smart Lighting")
st.write("Klasifikasi kondisi ruangan dari 55 sampel sinyal PIR per window (4 detik, sampling 13.75 Hz).")

with st.sidebar:
    st.header("Navigasi")
    page = st.radio("Pilih halaman", ["Dashboard & Prediction", "Dataset Analysis", "About Project"])
    st.divider()
    st.caption("Model: Random Forest hasil tuning (279 trees)")
    st.caption("Preprocessing: spike repair → DC removal → Butterworth bandpass → fitur spektral → pipeline model")

bundle = None
if os.path.exists(MODEL_PATH):
    try:
        bundle = load_bundle(MODEL_PATH)
    except Exception as e:
        st.error(f"Model gagal dimuat: {e}")
else:
    st.warning("File model belum ditemukan. Letakkan `pir_rf_final.joblib` dari hasil notebook ke folder `models/`.")

if page == "Dashboard & Prediction":
    st.subheader("Prediksi kondisi ruangan")
    st.info("Masukkan satu window sinyal PIR berisi 55 sampel. Format CSV batch juga didukung.")
    tab1, tab2 = st.tabs(["Input satu window", "Upload CSV batch"])

    with tab1:
        raw_text = st.text_area(
            "55 nilai PIR (pisahkan dengan koma, spasi, atau baris baru)",
            placeholder="Contoh: 10300, 10280, 10410, ...",
            height=110
        )
        if st.button("Analisis sinyal", type="primary", disabled=(bundle is None)):
            try:
                vals = np.fromstring(raw_text.replace(",", " "), sep=" ")
                if len(vals) != N:
                    st.error(f"Jumlah sampel yang terbaca: {len(vals)}. Harus tepat {N}.")
                else:
                    raw, filt, feats, pred, proba, saturated = predict_window(vals, bundle)
                    label = LABELS.get(pred, str(pred))
                    action, brightness, explanation = light_recommendation(label)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Kondisi ruangan", label)
                    c2.metric("Rekomendasi lampu", action)
                    c3.metric("Brightness simulasi", f"{brightness}%")
                    st.progress(brightness / 100)
                    st.caption(explanation + (" Window menyentuh batas ADC 16383." if saturated else ""))
                    show_signal_plot(raw, filt)
                    st.markdown("**Feature vector hasil ekstraksi**")
                    st.dataframe(feats.T.rename(columns={0: "Value"}), use_container_width=True)
                    if proba is not None:
                        st.markdown("**Probabilitas prediksi model**")
                        prob_df = pd.DataFrame({"Kelas": [LABELS.get(int(c), str(c)) for c in bundle["pipeline"].classes_],
                                                "Probability": proba})
                        st.bar_chart(prob_df.set_index("Kelas"))
            except Exception as e:
                st.error(f"Tidak dapat memproses input: {e}")

    with tab2:
        st.write("CSV harus memiliki kolom `PIR_1` sampai `PIR_55`. Setiap baris adalah satu window.")
        uploaded = st.file_uploader("Upload CSV sinyal PIR", type=["csv"], key="batch")
        if uploaded is not None:
            try:
                data = pd.read_csv(uploaded)
                cols = [f"PIR_{i}" for i in range(1, 56)]
                missing = [c for c in cols if c not in data.columns]
                if missing:
                    st.error("Kolom tidak lengkap: " + ", ".join(missing))
                elif st.button("Prediksi seluruh window", type="primary", key="batch_predict", disabled=(bundle is None)):
                    rows = []
                    for idx, row in data.iterrows():
                        raw, filt, feats, pred, proba, sat = predict_window(row[cols].values, bundle)
                        rows.append({"Window": idx + 1, "Prediction": LABELS.get(pred, str(pred)),
                                     "Saturated": sat})
                    result = pd.DataFrame(rows)
                    st.dataframe(result, use_container_width=True)
                    st.bar_chart(result["Prediction"].value_counts())
                    st.download_button("Download hasil prediksi CSV",
                                       result.to_csv(index=False).encode("utf-8"),
                                       "pirvision_predictions.csv", "text/csv")
            except Exception as e:
                st.error(f"Gagal membaca/memproses CSV: {e}")

elif page == "Dataset Analysis":
    st.subheader("Analisis dataset PIRvision")
    st.write("Upload dataset berlabel untuk menampilkan distribusi kelas. Label asli UCI: 0 = Vacancy, 1 = Stationary, 3 = Motion.")
    file = st.file_uploader("Upload dataset CSV berlabel", type=["csv"], key="eda")
    if file is not None:
        df = pd.read_csv(file)
        if "Label" not in df.columns:
            st.error("Dataset harus memiliki kolom Label.")
        else:
            counts = df["Label"].replace({3: 2}).map(LABELS).value_counts()
            a, b = st.columns(2)
            a.metric("Total window", f"{len(df):,}")
            b.metric("Jumlah kelas", counts.size)
            st.bar_chart(counts)
            st.dataframe(counts.rename("Jumlah window").to_frame(), use_container_width=True)
            pir_cols = [f"PIR_{i}" for i in range(1, 56)]
            if all(c in df.columns for c in pir_cols):
                st.caption("Preview sinyal dari baris pertama")
                st.line_chart(pd.DataFrame(df.loc[0, pir_cols].values, columns=["PIR"]).reset_index(names="Sample"))
    else:
        st.markdown("**Ringkasan EDA dari notebook**")
        eda = pd.DataFrame({"Kelas": ["Vacancy", "Stationary", "Motion"],
                            "Jumlah": [6247, 833, 571],
                            "Persentase": [81.6, 10.9, 7.5]})
        st.dataframe(eda, hide_index=True, use_container_width=True)
        st.bar_chart(eda.set_index("Kelas")["Jumlah"])
        st.warning("Dataset penuh belum di-upload pada sesi ini. Grafik di atas memakai ringkasan yang tercatat di notebook.")

else:
    st.subheader("Tentang project")
    st.markdown("""
**Tujuan:** mendeteksi Vacancy, Stationary, dan Motion dari spektrum sinyal PIR untuk mendukung adaptive smart lighting.

**Dataset:** PIRvision_FoG_presence_detection dari UCI Machine Learning Repository. Setiap window berisi 55 sampel selama 4 detik dengan sampling rate 13.75 Hz.

**Alur pemrosesan:**
1. Membaca 55 sampel PIR.
2. Memperbaiki spike ekstrem pada sinyal.
3. Menandai saturasi ADC tanpa membuang window.
4. Menghilangkan DC offset.
5. Butterworth bandpass 0.3–6 Hz.
6. Ekstraksi fitur domain waktu dan frekuensi.
7. Memilih 15 fitur dan meneruskannya ke pipeline model (StandardScaler + Random Forest).

**Catatan:** brightness pada dashboard merupakan rekomendasi simulasi. Aplikasi ini belum terhubung langsung ke ESP32 atau LED WS2812B.
""")
    st.subheader("Hasil evaluasi dari notebook")
    metrics = pd.DataFrame({
        "Metric": ["5-fold CV macro-F1", "OOF macro-F1", "OOF accuracy", "Recall Vacancy", "Recall Stationary", "Recall Motion"],
        "Value": ["0.865 ± 0.034", "0.884", "0.959", "0.981", "0.892", "0.818"]
    })
    st.dataframe(metrics, hide_index=True, use_container_width=True)
