"""Streamlit interface for the wine cultivar classifier."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import streamlit as st

NAMA_MAHASISWA = "Rajza Muhammad Yasyfa Fajri Sidiq"
NIM = "23552011039"
KELAS = "TIF RP 23D"

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model_kasus01.joblib"
FEATURE_LABELS = {
    "alcohol": "Alcohol",
    "malic_acid": "Malic acid",
    "ash": "Ash",
    "alcalinity_of_ash": "Alcalinity of ash",
    "magnesium": "Magnesium",
    "total_phenols": "Total phenols",
    "flavanoids": "Flavanoids",
    "nonflavanoid_phenols": "Nonflavanoid phenols",
    "proanthocyanins": "Proanthocyanins",
    "color_intensity": "Color intensity",
    "hue": "Hue",
    "od280_od315_of_diluted_wines": "OD280/OD315 of diluted wines",
    "proline": "Proline",
}
REQUIRED_ARTIFACT_KEYS = {
    "pipeline",
    "model_name",
    "feature_names",
    "target_classes",
    "feature_stats",
    "sample_presets",
    "cv_results",
    "test_metrics",
}


st.set_page_config(
    page_title="Klasifikasi Kultivar Anggur",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_artifact() -> dict[str, Any]:
    """Load the serialized pipeline and its UI metadata once per session."""
    artifact = joblib.load(MODEL_PATH)
    missing_keys = REQUIRED_ARTIFACT_KEYS - set(artifact)
    if missing_keys:
        raise ValueError(
            f"Model artifact is missing required fields: {sorted(missing_keys)}"
        )
    return artifact


def render_probability_chart(
    class_names: list[str], probabilities: list[float], predicted: str
) -> None:
    """Render accessible horizontal probability bars."""
    rows = []
    for label, probability in zip(class_names, probabilities):
        color = "wine" if label == predicted else "sage"
        rows.append(
            '<div class="bar-row">'
            f'<span class="bar-label">{escape(label)}</span>'
            '<div class="bar-track">'
            f'<span class="bar-fill {color}" style="width:{probability:.1%}"></span>'
            "</div>"
            f'<span class="bar-value">{probability:.1%}</span>'
            "</div>"
        )
    st.markdown(
        '<div class="bar-chart" role="img" aria-label="Probabilitas setiap kultivar">'
        + "".join(rows)
        + "</div>",
        unsafe_allow_html=True,
    )


def render_cv_chart(cv_results: dict[str, Any]) -> None:
    """Render side-by-side CV score bars for each candidate model."""
    rows = []
    for model_name, metrics in cv_results.items():
        bars = []
        for label, metric_name in (
            ("Accuracy", "accuracy"),
            ("F1-macro", "f1_macro"),
        ):
            score = metrics[metric_name]["mean"]
            bars.append(
                '<div class="mini-bar-row">'
                f'<span class="mini-bar-label">{label}</span>'
                '<div class="bar-track">'
                f'<span class="bar-fill {metric_name}" style="width:{score:.1%}"></span>'
                "</div>"
                f'<span class="bar-value">{score:.3f}</span>'
                "</div>"
            )
        rows.append(
            '<div class="cv-model">'
            f'<strong>{escape(model_name)}</strong>'
            + "".join(bars)
            + "</div>"
        )
    st.markdown(
        '<div class="cv-chart" role="img" aria-label="Perbandingan skor cross-validation">'
        + "".join(rows)
        + "</div>",
        unsafe_allow_html=True,
    )


def render_confusion_matrix(
    matrix: list[list[int]], class_names: list[str]
) -> None:
    """Render the stored test confusion matrix as a labeled color table."""
    maximum = max((value for row in matrix for value in row), default=1) or 1
    light = (245, 240, 233)
    dark = (113, 54, 74)
    header = "".join(f"<th>{escape(label)}</th>" for label in class_names)
    rows = []
    for label, row in zip(class_names, matrix):
        cells = []
        for value in row:
            strength = value / maximum
            rgb = tuple(
                round(start + (end - start) * strength)
                for start, end in zip(light, dark)
            )
            color = "#{:02x}{:02x}{:02x}".format(*rgb)
            text_color = "#fffdf9" if strength > 0.55 else "#3c202b"
            cells.append(
                f'<td style="background:{color};color:{text_color}">{value}</td>'
            )
        rows.append(f"<tr><th>{escape(label)}</th>{''.join(cells)}</tr>")
    st.markdown(
        '<table class="confusion-table">'
        f"<thead><tr><th>Aktual ↓ / Prediksi →</th>{header}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>",
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <style>
    :root {
        --wine-ink: #3c202b;
        --wine: #71364a;
        --sage: #829582;
        --paper: #f7f4ee;
        --panel: #fffdf9;
        --muted: #716b65;
    }
    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--paper);
        color: var(--wine-ink);
    }
    [data-testid="stSidebar"] {
        background: #f0ebe3;
        border-right: 1px solid #e4ddd2;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 2rem;
    }
    .block-container {
        max-width: 1280px;
        padding-top: 3.8rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3 {
        color: var(--wine-ink);
        letter-spacing: -0.025em;
    }
    h1 {
        font-family: Georgia, "Times New Roman", serif;
        font-weight: 500;
    }
    .eyebrow {
        color: var(--wine);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }
    .hero-copy {
        color: var(--muted);
        font-size: 1rem;
        max-width: 760px;
        line-height: 1.65;
        margin-top: -0.4rem;
    }
    .identity-name {
        color: var(--wine-ink);
        font-family: Georgia, "Times New Roman", serif;
        font-size: 1.2rem;
        line-height: 1.3;
        margin: 0.25rem 0 0.75rem;
    }
    .identity-detail {
        color: var(--muted);
        font-size: 0.86rem;
        line-height: 1.8;
    }
    .bar-chart, .cv-chart {
        background: var(--panel);
        border: 1px solid #e9e2d9;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
    }
    .bar-row, .mini-bar-row {
        display: grid;
        grid-template-columns: minmax(7rem, 0.9fr) minmax(7rem, 2fr) 3.5rem;
        align-items: center;
        gap: 0.8rem;
        margin: 0.65rem 0;
    }
    .bar-label, .mini-bar-label, .bar-value {
        color: var(--wine-ink);
        font-size: 0.88rem;
    }
    .bar-value {
        font-variant-numeric: tabular-nums;
        text-align: right;
        font-weight: 650;
    }
    .bar-track {
        background: #eee8df;
        border-radius: 999px;
        height: 0.65rem;
        overflow: hidden;
    }
    .bar-fill {
        border-radius: inherit;
        display: block;
        height: 100%;
    }
    .bar-fill.wine, .bar-fill.accuracy { background: #71364a; }
    .bar-fill.sage, .bar-fill.f1_macro { background: #829582; }
    .cv-model + .cv-model {
        border-top: 1px solid #e9e2d9;
        margin-top: 1rem;
        padding-top: 0.75rem;
    }
    .confusion-table {
        border-collapse: separate;
        border-spacing: 0.35rem;
        width: 100%;
    }
    .confusion-table th, .confusion-table td {
        border-radius: 7px;
        padding: 0.65rem 0.5rem;
        text-align: center;
    }
    .confusion-table th {
        color: var(--wine-ink);
        font-size: 0.8rem;
        font-weight: 650;
    }
    .confusion-table td {
        font-variant-numeric: tabular-nums;
        font-weight: 700;
    }
    div.stButton > button, div.stFormSubmitButton > button {
        border-radius: 9px;
        font-weight: 600;
        min-height: 2.7rem;
    }
    div.stFormSubmitButton > button {
        background: var(--wine);
        border-color: var(--wine);
        color: white;
    }
    div.stFormSubmitButton > button:hover {
        background: #54283a;
        border-color: #54283a;
        color: white;
    }
    div[data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid #e9e2d9;
        border-radius: 12px;
        padding: 0.9rem 1rem;
    }
    div[data-testid="stMetricLabel"] {
        color: var(--muted);
    }
    div[data-testid="stMetricValue"] {
        color: var(--wine-ink);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="eyebrow">UTS · Intelegensi Buatan · Kasus 01</div>',
    unsafe_allow_html=True,
)
st.title("Analisis kultivar anggur")
st.markdown(
    '<p class="hero-copy">Masukkan hasil analisis kimia untuk memperkirakan kultivar '
    "sampel. Pilih preset untuk mencoba contoh, atau isi nilai pengukuran sendiri.</p>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        '<div class="eyebrow">Identitas mahasiswa</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="identity-name">{NAMA_MAHASISWA}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="identity-detail">NIM&nbsp;&nbsp; {NIM}<br>Kelas&nbsp; {KELAS}</div>',
        unsafe_allow_html=True,
    )

if not MODEL_PATH.is_file():
    st.error(
        "Artifact model belum tersedia. Jalankan `python latih.py` terlebih dahulu."
    )
    st.stop()

with st.spinner("Memuat pipeline model..."):
    import joblib
    import pandas as pd

    # Import the class before joblib resolves the serialized pipeline.
    from fitur import WINE_FEATURES, WineFeatureEngineer

    artifact = load_artifact()
feature_names = artifact["feature_names"]
target_classes = artifact["target_classes"]
feature_stats = artifact["feature_stats"]

if feature_names != list(WINE_FEATURES):
    raise ValueError("Artifact feature_names do not match fitur.WINE_FEATURES.")
if set(feature_stats) != set(feature_names):
    raise ValueError("Artifact feature_stats do not cover all raw input features.")

with st.sidebar:
    st.divider()
    st.markdown('<div class="eyebrow">Model aktif</div>', unsafe_allow_html=True)
    st.markdown(f"**{artifact['model_name']}**")
    st.caption(
        f"{len(feature_names)} fitur kimia · {len(target_classes)} kelas kultivar"
    )

prediction_tab, performance_tab = st.tabs(
    ["Prediksi kultivar", "Performa model"]
)

with prediction_tab:
    st.subheader("Sampel baru")
    st.caption(
        "Nilai awal menggunakan median data train. Batas input mengikuti rentang "
        "data train yang tersimpan bersama model."
    )

    input_keys = {feature: f"wine_input_{feature}" for feature in feature_names}
    for feature in feature_names:
        st.session_state.setdefault(
            input_keys[feature], float(feature_stats[feature]["median"])
        )

    st.markdown("**Coba contoh sampel**")
    preset_columns = st.columns(len(target_classes))
    for index, label in enumerate(target_classes):
        with preset_columns[index]:
            if st.button(
                f"Isi {label}",
                key=f"preset_{index}",
                width="stretch",
            ):
                preset = artifact["sample_presets"][label]
                for feature in feature_names:
                    st.session_state[input_keys[feature]] = float(preset[feature])
                st.session_state.pop("wine_prediction_result", None)
                st.rerun()

    with st.form("wine_prediction_form"):
        input_columns = st.columns(3)
        input_values: dict[str, float] = {}
        for index, feature in enumerate(feature_names):
            stats = feature_stats[feature]
            is_integer = feature in {"magnesium", "proline"}
            with input_columns[index % len(input_columns)]:
                input_values[feature] = st.number_input(
                    FEATURE_LABELS[feature],
                    min_value=float(stats["min"]),
                    max_value=float(stats["max"]),
                    step=1.0 if is_integer else 0.01,
                    format="%.0f" if is_integer else "%.2f",
                    key=input_keys[feature],
                    help=f"Rentang data train: {stats['min']:g}–{stats['max']:g}",
                )
        submitted = st.form_submit_button(
            "Prediksi kultivar",
            width="stretch",
        )

    if submitted:
        raw_input = pd.DataFrame([input_values], columns=feature_names)
        pipeline = artifact["pipeline"]
        prediction = str(pipeline.predict(raw_input)[0])
        probability_values = pipeline.predict_proba(raw_input)[0]
        probability_classes = [str(label) for label in pipeline.classes_]
        st.session_state["wine_prediction_result"] = {
            "prediction": prediction,
            "classes": probability_classes,
            "probabilities": [float(value) for value in probability_values],
        }

    result = st.session_state.get("wine_prediction_result")
    if result:
        st.markdown("---")
        st.subheader("Hasil prediksi")
        result_column, probability_column = st.columns([0.8, 1.2])
        with result_column:
            st.metric("Kultivar terprediksi", result["prediction"])
            st.caption("Prediksi berdasarkan seluruh fitur kimia yang dimasukkan.")
        with probability_column:
            probability_table = pd.DataFrame(
                {
                    "Kultivar": result["classes"],
                    "Probabilitas": [
                        f"{probability:.1%}"
                        for probability in result["probabilities"]
                    ],
                }
            )
            st.dataframe(
                probability_table,
                hide_index=True,
                width="stretch",
            )
        render_probability_chart(
            result["classes"],
            result["probabilities"],
            result["prediction"],
        )

with performance_tab:
    st.subheader("Perbandingan cross-validation")
    st.caption(
        "Skor dihitung pada data train dengan StratifiedKFold 5-fold; "
        "F1-macro menjadi dasar pemilihan model."
    )
    cv_results = artifact["cv_results"]
    render_cv_chart(cv_results)

    cv_rows = []
    for model_name, metrics in cv_results.items():
        cv_rows.append(
            {
                "Algoritma": model_name,
                "Accuracy (mean)": metrics["accuracy"]["mean"],
                "Accuracy (std)": metrics["accuracy"]["std"],
                "F1-macro (mean)": metrics["f1_macro"]["mean"],
                "F1-macro (std)": metrics["f1_macro"]["std"],
            }
        )
    st.dataframe(
        pd.DataFrame(cv_rows).set_index("Algoritma").round(4),
        width="stretch",
    )

    with st.expander("Skor setiap fold"):
        fold_rows = []
        for model_name, metrics in cv_results.items():
            for fold_index, (accuracy, f1_macro) in enumerate(
                zip(
                    metrics["accuracy"]["fold_scores"],
                    metrics["f1_macro"]["fold_scores"],
                ),
                start=1,
            ):
                fold_rows.append(
                    {
                        "Algoritma": model_name,
                        "Fold": fold_index,
                        "Accuracy": accuracy,
                        "F1-macro": f1_macro,
                    }
                )
        st.dataframe(
            pd.DataFrame(fold_rows).round(4),
            hide_index=True,
            width="stretch",
        )

    st.markdown("---")
    st.subheader("Evaluasi data test")
    test_metrics = artifact["test_metrics"]
    metric_columns = st.columns(4)
    primary_metrics = [
        ("Accuracy", "accuracy"),
        ("Precision · macro", "precision_macro"),
        ("Recall · macro", "recall_macro"),
        ("F1-score · macro", "f1_macro"),
    ]
    for column, (label, metric_key) in zip(metric_columns, primary_metrics):
        with column:
            st.metric(label, f"{test_metrics[metric_key]:.1%}")

    weighted_metrics = pd.DataFrame(
        [
            {
                "Metrik": "Precision",
                "Macro": test_metrics["precision_macro"],
                "Weighted": test_metrics["precision_weighted"],
            },
            {
                "Metrik": "Recall",
                "Macro": test_metrics["recall_macro"],
                "Weighted": test_metrics["recall_weighted"],
            },
            {
                "Metrik": "F1-score",
                "Macro": test_metrics["f1_macro"],
                "Weighted": test_metrics["f1_weighted"],
            },
        ]
    ).set_index("Metrik").round(4)
    st.dataframe(
        weighted_metrics,
        width="stretch",
    )

    confusion_column, report_column = st.columns([1, 1.15])
    with confusion_column:
        render_confusion_matrix(
            test_metrics["confusion_matrix"],
            test_metrics["confusion_matrix_labels"],
        )
    with report_column:
        st.markdown("**Classification report**")
        st.code(test_metrics["classification_report"], language="text")