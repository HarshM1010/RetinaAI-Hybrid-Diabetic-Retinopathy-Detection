from src.model_manager import ModelManager
from src.report_generator import generate_report
import streamlit as st
import numpy as np
import pandas as pd
import hashlib

from pathlib import Path
from PIL import Image

from src.explainability import occlusion_sensitivity
from src.explainability_v2 import occlusion_sensitivity_v2

from ui.components import (
    load_css,
    hero,
    section_header,
    metric_cards,
    severity_card,
    research_disclaimer,
    footer
)

from ui.charts import (
    test_comparison_chart,
    validation_evolution_chart,
    class_recall_chart,
    feature_reduction_chart
)

# ========================================
# PAGE CONFIGURATION
# ========================================

st.set_page_config(
    page_title="RetinaAI",
    page_icon="👁️",
    layout="wide"
)

load_css()

ROOT = Path(__file__).resolve().parent

V6 = ROOT / "experiments/version_6_finetuning"

EVAL = V6 / "final_evaluation"

LABELS = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative"
]

COLORS = [
    "#168C91",
    "#759B45",
    "#C49C35",
    "#D47C35",
    "#B94D50"
]


# ========================================
# MODEL LOADING
# ========================================

@st.cache_resource
def load_model_manager():
    return ModelManager()


def load_predictor():
    return load_model_manager().get_model("V6")

# ========================================
# SIDEBAR
# ========================================

st.sidebar.title("RetinaAI")

st.sidebar.caption(
    "Hybrid Diabetic Retinopathy Analysis"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "DR Prediction",
        "Compare Models",
        "Sample Gallery",
        "Model Analytics",
        "Research Comparison",
        "Architecture",
        "About"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    "**Primary model:** V6 Hybrid APSO-SVM"
)

st.sidebar.caption(
    "Academic research prototype. "
    "Not intended for clinical diagnosis."
)


# ========================================
# HOME PAGE
# ========================================


if page == "Home":

    hero(
        title="Intelligent Retinal Analysis",
        subtitle=(
            "An explainable hybrid deep learning "
            "framework for diabetic retinopathy "
            "detection and severity classification."
        ),
        eyebrow="RETINAAI | RESEARCH EDITION"
    )

    metric_cards()

    st.divider()

    section_header(
        "Research Performance",
        "Evaluation on the APTOS 2019 dataset."
    )

    a, b = st.columns(2)

    with a:

        st.markdown("**Test Performance Comparison**")

        st.plotly_chart(
            test_comparison_chart(),
            use_container_width=True
        )

    with b:

        st.markdown("**APSO Feature Optimization**")

        st.plotly_chart(
            feature_reduction_chart(),
            use_container_width=True
        )

    section_header("Model Development History")

    st.plotly_chart(
        validation_evolution_chart(),
        use_container_width=True
    )

    st.divider()

    section_header("Disease Severity Classification")

    cols = st.columns(5)

    descriptions = [
        "No diabetic retinopathy",
        "Mild non-proliferative DR",
        "Moderate non-proliferative DR",
        "Severe non-proliferative DR",
        "Proliferative DR"
    ]

    for grade, col in enumerate(cols):

        with col:

            st.markdown(f"### Grade {grade}")

            st.write(LABELS[grade])

            st.caption(descriptions[grade])

    st.divider()

    section_header("Project Methodology")

    a, b, c = st.columns(3)

    with a:

        st.markdown("### Hybrid CNN")

        st.write(
            "GoogleNet and ResNet-50 generate "
            "complementary retinal features."
        )

    with b:

        st.markdown("### APSO Optimization")

        st.write(
            "Adaptive Particle Swarm Optimization "
            "selects 1,001 out of 2,000 features."
        )

    with c:

        st.markdown("### Explainable AI")

        st.write(
            "Occlusion sensitivity visualizes "
            "regions influencing model predictions."
        )

    research_disclaimer()

    footer()



# ========================================
# PREDICTION PAGE
# ========================================

elif page == "DR Prediction":

    st.title("Retinal Image Analysis")

    st.caption(
        "Upload a retinal fundus photograph "
        "to obtain an experimental severity prediction."
    )

    uploaded = st.file_uploader(
        "Upload fundus image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded is not None:

        try:

            rgb = np.array(
                Image.open(uploaded).convert("RGB")
            )

        except Exception:

            st.error("Unable to read this image.")
            st.stop()

        image_key = hashlib.sha256(
            uploaded.getvalue()
        ).hexdigest()

        if st.session_state.get(
            "image_key"
        ) != image_key:

            st.session_state["image_key"] = image_key
            st.session_state.pop("prediction", None)
            st.session_state.pop("explanation", None)

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                rgb,
                caption="Original fundus image",
                use_container_width=True
            )

        with col2:

            st.subheader("Analysis Settings")

            st.write("Model: V6 Hybrid APSO-SVM")
            st.write("Selected features: 1,001")

            if st.button(
                "Analyze Retinal Image",
                type="primary"
            ):

                with st.spinner(
                    "Loading model and analyzing image..."
                ):

                    predictor = load_predictor()

                    st.session_state[
                        "prediction"
                    ] = predictor.predict(rgb)

                    st.session_state.pop(
                        "explanation", None
                    )

        if "prediction" in st.session_state:

            result = st.session_state["prediction"]

            grade = int(result["grade"])

            st.divider()

            a, b = st.columns(2)

            with a:

                st.subheader("Model Prediction")

                severity_card(
                    grade=result["grade"],
                    version="V6"
                )

                st.write(
                    "Any DR output:",
                    "Detected" if grade >= 1
                    else "Not detected"
                )

                st.write(
                    "Moderate-or-worse threshold:",
                    "Positive" if grade >= 2
                    else "Negative"
                )

            with b:

                st.image(
                    result["processed"],
                    caption="Morphological preprocessing",
                    use_container_width=True
                )

            st.warning(
                "This is an experimental model output, "
                "not a medical diagnosis. Incorrect "
                "classification is possible."
            )

            with st.expander(
                "View raw SVM decision scores"
            ):

                scores = pd.DataFrame({
                    "Severity": LABELS,
                    "Decision score":
                        result["scores"]
                })

                st.dataframe(
                    scores,
                    hide_index=True
                )

                st.caption(
                    "Decision scores are not "
                    "calibrated probabilities."
                )

            st.divider()

            st.subheader("Explainable AI")

            mode = st.selectbox(
                "Explanation method",
                [
                    "Standard — faster",
                    "Foreground-restricted — detailed"
                ]
            )

            if st.button("Generate Explanation"):

                with st.spinner(
                    "Evaluating image occlusions..."
                ):

                    predictor = load_predictor()

                    if mode.startswith("Standard"):

                        explanation = (
                            occlusion_sensitivity(
                                predictor,
                                rgb,
                                patch_size=32,
                                stride=16,
                                batch_size=8
                            )
                        )

                    else:

                        explanation = (
                            occlusion_sensitivity_v2(
                                predictor,
                                rgb,
                                patch_size=24,
                                stride=8,
                                batch_size=8
                            )
                        )

                    st.session_state[
                        "explanation"
                    ] = explanation

                    st.session_state[
                        "explanation_mode"
                    ] = mode

            if "explanation" in st.session_state:

                explanation = st.session_state[
                    "explanation"
                ]

                st.caption(
                    st.session_state[
                        "explanation_mode"
                    ]
                )

                a, b = st.columns(2)

                with a:

                    st.image(
                        explanation["processed"],
                        caption="Preprocessed retinal image",
                        use_container_width=True
                    )

                with b:

                    st.image(
                        explanation["overlay"],
                        caption="Occlusion sensitivity overlay",
                        use_container_width=True
                    )

                st.caption(
                    "Highlighted regions influence "
                    "the model's prediction under "
                    "the selected masking method. "
                    "They are not validated lesion locations."
                )

            st.divider()

            st.subheader("Download Analysis Report")

            report = generate_report(
                rgb=rgb,
                result=result,
                explanation=st.session_state.get(
                    "explanation"
                )
            )

            st.download_button(
                label="Download PDF Report",
                data=report,
                file_name="RetinaAI_Analysis_Report.pdf",
                mime="application/pdf"
            )


# ========================================
# SAMPLE GALLERY PAGE
# ========================================



elif page == "Sample Gallery":

    st.title("Retinal Image Gallery")

    st.caption(
        "APTOS validation samples for "
        "educational demonstrations."
    )

    gallery = (
        ROOT / "v3_reference/verification"
    )

    csv_path = (
        gallery / "expected_predictions.csv"
    )

    if not csv_path.exists():

        st.warning(
            "Verification samples are missing."
        )

    else:

        samples = pd.read_csv(csv_path)

        for row in samples.itertuples():

            path = gallery / row.filename

            if not path.is_file():
                continue

            a, b = st.columns([1, 2])

            with a:

                st.image(
                    str(path),
                    width=240
                )

            with b:

                grade = int(row.actual_grade)

                st.subheader(
                    f"Grade {grade} — "
                    f"{LABELS[grade]}"
                )

                st.write(
                    "Actual dataset label:",
                    LABELS[grade]
                )

                st.write(
                    "Source: APTOS 2019 "
                    "validation dataset"
                )

                
                if st.button(
                    "Analyze This Sample",
                    key=f"analyze_sample_{grade}"
                ):

                    with st.spinner("Analyzing sample..."):

                        with Image.open(path) as im:

                            sample_rgb = np.array(
                                im.convert("RGB")
                            )

                        manager = load_model_manager()

                        result = manager.predict(
                            sample_rgb,
                            version="V6"
                        )

                        st.session_state[
                            f"sample_result_{grade}"
                        ] = result

                if f"sample_result_{grade}" in st.session_state:

                    sample_result = st.session_state[
                        f"sample_result_{grade}"
                    ]

                    severity_card(
                        sample_result["grade"],
                        version="V6"
                    )

                    st.write(
                        "Actual dataset label:",
                        LABELS[grade]
                    )

                    st.write(
                        "Predicted label:",
                        sample_result["label"]
                    )

                    st.write(
                        "Inference time:",
                        f"{sample_result['inference_seconds']:.3f} seconds"
                    )

                st.download_button(
                    "Download Sample Image",
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime="application/octet-stream",
                    key=f"sample_{grade}"
                )

            st.divider()

        st.caption(
            "These selected examples are intended "
            "for demonstration, not for estimating "
            "overall model accuracy."
        )


# ========================================
# MODEL ANALYTICS PAGE
# ========================================


elif page == "Compare Models":

    st.title("Hybrid Model Comparison")

    st.caption(
        "Compare the research-aligned frozen "
        "CNN model with our enhanced fine-tuned "
        "hybrid architecture."
    )

    a, b = st.columns(2)

    with a:
        st.subheader("V3 — Research-aligned")
        st.metric("Test Accuracy", "77.76%")
        st.write("Frozen CNNs")
        st.write("976 selected features")

    with b:
        st.subheader("V6 — Enhanced")
        st.metric(
            "Test Accuracy",
            "80.08%",
            "+2.32 pp"
        )
        st.write("Fine-tuned CNNs")
        st.write("1,001 selected features")

    st.divider()

    uploaded_compare = st.file_uploader(
        "Upload retinal fundus image",
        type=["png", "jpg", "jpeg"],
        key="compare_upload"
    )

    if uploaded_compare is not None:

        try:

            rgb = np.array(
                Image.open(
                    uploaded_compare
                ).convert("RGB")
            )

        except Exception:

            st.error("Unable to read image.")
            st.stop()

        image_key = hashlib.sha256(
            uploaded_compare.getvalue()
        ).hexdigest()

        if st.session_state.get(
            "compare_image_key"
        ) != image_key:

            st.session_state[
                "compare_image_key"
            ] = image_key

            st.session_state.pop(
                "dual_results", None
            )

            st.session_state.pop(
                "dual_explanations", None
            )

        st.image(
            rgb,
            caption="Uploaded fundus image",
            width=350
        )

        if st.button(
            "Compare Both Models",
            type="primary"
        ):

            with st.spinner(
                "Running both hybrid models..."
            ):

                manager = load_model_manager()

                st.session_state[
                    "dual_results"
                ] = manager.compare(rgb)

                st.session_state.pop(
                    "dual_explanations", None
                )

        if "dual_results" in st.session_state:

            results = st.session_state[
                "dual_results"
            ]

            st.subheader("Prediction Comparison")

            columns = st.columns(2)

            for col, version in zip(
                columns, ["V3", "V6"]
            ):

                result = results[version]

                grade = int(result["grade"])

                with col:

                    st.markdown(
                        f"### {version} Prediction"
                    )

                    severity_card(
                        grade=result["grade"],
                        version=version
                    )

                    st.metric(
                        "Inference Time",
                        f"{result['inference_seconds']:.3f} s"
                    )

                    st.image(
                        result["processed"],
                        caption="Preprocessed image"
                    )

                    st.write(
                        "Selected features:",
                        result["metadata"]["features"]
                    )

            same = (
                results["V3"]["grade"] ==
                results["V6"]["grade"]
            )

            if same:

                st.info(
                    "Both models predicted "
                    "the same severity grade."
                )

            else:

                st.warning(
                    "The models disagree on "
                    "the severity grade."
                )

            st.caption(
                "Model agreement does not "
                "establish prediction correctness."
            )

            st.divider()

            st.subheader(
                "Comparative Explainable AI"
            )

            if st.button(
                "Generate Both Heatmaps"
            ):

                manager = load_model_manager()

                explanations = {}

                progress = st.progress(0)

                for i, version in enumerate(
                    ["V3", "V6"]
                ):

                    with st.spinner(
                        f"Generating {version} "
                        "explanation..."
                    ):

                        model = manager.get_model(
                            version
                        )

                        explanations[version] = (
                            occlusion_sensitivity(
                                model,
                                rgb,
                                patch_size=32,
                                stride=16,
                                batch_size=8
                            )
                        )

                    progress.progress(
                        (i + 1) / 2
                    )

                st.session_state[
                    "dual_explanations"
                ] = explanations

            if "dual_explanations" in (
                st.session_state
            ):

                explanations = st.session_state[
                    "dual_explanations"
                ]

                a, b = st.columns(2)

                with a:

                    st.image(
                        explanations["V3"]["overlay"],
                        caption="V3 Explanation"
                    )

                with b:

                    st.image(
                        explanations["V6"]["overlay"],
                        caption="V6 Explanation"
                    )

                st.caption(
                    "Heatmaps are independently "
                    "normalized. They are not "
                    "validated lesion locations."
                )

            st.divider()

            st.subheader("Export Comparison")

            report = pd.DataFrame([
                {
                    "model": version,
                    "predicted_grade":
                        result["grade"],
                    "predicted_label":
                        result["label"],
                    "selected_features":
                        result["metadata"]["features"],
                    "inference_seconds":
                        result["inference_seconds"],
                    "research_test_accuracy":
                        result["metadata"]["test_accuracy"]
                }

                for version, result
                in results.items()
            ])

            st.dataframe(
                report,
                hide_index=True
            )

            st.download_button(
                "Download Comparison CSV",
                data=report.to_csv(index=False),
                file_name="retinaai_comparison.csv",
                mime="text/csv"
            )

            st.subheader("Individual Model Reports")

            report_cols = st.columns(2)

            explanations = st.session_state.get(
                "dual_explanations", {}
            )

            for col, version in zip(
                report_cols, ["V3", "V6"]
            ):

                with col:

                    pdf = generate_report(
                        rgb=rgb,
                        result=results[version],
                        explanation=explanations.get(
                            version
                        )
                    )

                    st.download_button(
                        label=f"Download {version} PDF",
                        data=pdf,
                        file_name=f"RetinaAI_{version}_Report.pdf",
                        mime="application/pdf",
                        key=f"download_pdf_{version}"
                    )

            st.warning(
                "Academic research prototype. "
                "Not intended for clinical "
                "diagnosis or treatment decisions."
            )

elif page == "Model Analytics":

    st.title("Model Performance Analytics")

    a, b, c, d = st.columns(4)

    a.metric("Test Accuracy", "80.08%")
    b.metric("Macro F1", "64.10%")
    c.metric("Macro Recall", "62.37%")
    d.metric("QWK", "0.8388")

    st.subheader("V6 Class-wise Test Recall")

    st.plotly_chart(
        class_recall_chart(),
        use_container_width=True
    )

    metrics_path = EVAL / "test_metrics.csv"

    if metrics_path.exists():

        st.subheader("Test Evaluation")

        st.dataframe(
            pd.read_csv(metrics_path),
            hide_index=True
        )

    binary_path = EVAL / "binary_test_metrics.csv"

    if binary_path.exists():

        st.subheader("Binary Classification")

        st.dataframe(
            pd.read_csv(binary_path),
            hide_index=True
        )

    st.subheader("Test Confusion Matrices")

    a, b = st.columns(2)

    with a:

        p = EVAL / "v6_final_test_confusion.png"

        if p.exists():
            st.image(str(p))

    with b:

        p = EVAL / "v6_normalized_confusion.png"

        if p.exists():
            st.image(str(p))

    ci_path = (
        EVAL / "bootstrap_confidence_intervals.csv"
    )

    if ci_path.exists():

        st.subheader("95% Confidence Intervals")

        st.dataframe(
            pd.read_csv(ci_path),
            hide_index=True
        )


# ========================================
# RESEARCH COMPARISON PAGE
# ========================================

elif page == "Research Comparison":

    st.title("Experimental Research Comparison")

    comparison = pd.DataFrame({
        "Model": [
            "V1 Initial APSO",
            "V2 SVM tuning",
            "V3 Improved APSO",
            "V4 Full balancing",
            "V5 Retinal cropping",
            "V6 Without APSO",
            "V6 Final"
        ],

        "Accuracy": [
            80.764,
            80.764,
            82.2647,
            81.4461,
            79.2633,
            82.1282,
            82.5375
        ],

        "Macro F1": [
            64.0031,
            64.0031,
            66.3066,
            62.1547,
            61.5872,
            65.7345,
            66.8163
        ]
    })

    st.caption(
        "All values below are validation results."
    )

    st.bar_chart(
        comparison.set_index("Model")
    )

    st.dataframe(
        comparison,
        hide_index=True
    )

    st.subheader("Research-aligned vs Enhanced Model")

    st.table(pd.DataFrame({
        "Component": [
            "CNN training",
            "Selected features",
            "Feature reduction",
            "Validation accuracy",
            "Validation macro F1",
            "Test accuracy",
            "Test macro F1",
            "Test macro precision",
            "Test macro recall",
            "Test QWK"
        ],

        "V3": [
            "Frozen",
            "976",
            "51.20%",
            "82.26%",
            "66.31%",
            "77.76%",
            "60.08%",
            "61.27%",
            "59.71%",
            "0.8296"
        ],

        "V6": [
            "Fine-tuned",
            "1001",
            "49.95%",
            "82.54%",
            "66.82%",
            "80.08%",
            "64.10%",
            "66.83%",
            "62.37%",
            "0.8388"
        ]
    }))



# ========================================
# ARCHITECTURE PAGE
# ========================================

elif page == "Architecture":

    st.title("System Architecture")

    st.graphviz_chart("""
    digraph {
        rankdir=TB;
        node [shape=box, style="rounded"];

        A [label="Retinal Fundus Image"];
        B [label="Morphological Preprocessing"];
        C [label="Fine-tuned GoogleNet\\n1000 Features"];
        D [label="Fine-tuned ResNet50\\n1000 Features"];
        E [label="Hybrid Fusion\\n2000 Features"];
        F [label="APSO\\n1001 Selected Features"];
        G [label="StandardScaler + RBF SVM"];
        H [label="Five-Class Severity Prediction"];
        I [label="Occlusion Sensitivity"];

        A -> B;
        B -> C;
        B -> D;
        C -> E;
        D -> E;
        E -> F;
        F -> G;
        G -> H;
        H -> I;
    }
    """)

    st.subheader("Technical Configuration")

    st.json({
        "dataset": "APTOS 2019",
        "original_images": 3662,
        "image_size": "224 x 224",
        "hybrid_features": 2000,
        "selected_features": 1001,
        "apso_particles": 20,
        "apso_iterations": 25,
        "classifier": "RBF SVM",
        "C": 1,
        "gamma": "scale",
        "class_weight": "balanced"
    })


# ========================================
# ABOUT PAGE
# ========================================

else:

    st.title("About RetinaAI")

    st.write(
        "A final-year academic project inspired "
        "by lesion-based diabetic retinopathy "
        "classification using hybrid deep learning."
    )

    st.subheader("Dataset")

    st.write(
        "APTOS 2019 Blindness Detection, "
        "containing 3,662 labeled fundus images."
    )

    st.subheader("Limitations")

    st.markdown("""
    - Minority severity classes remain difficult
      to classify accurately.
    - Patient-level separation is not verified.
    - External clinical validation is unavailable.
    - SVM scores are not calibrated probabilities.
    - Explanation maps do not establish lesion locations.
    - Non-fundus and poor-quality images may produce
      unreliable predictions.
    - This system is not a clinical diagnostic tool.
    """)

    st.subheader("Research Paper")

    st.write(
        "A Lesion-Based Diabetic Retinopathy "
        "Detection Through Hybrid Deep Learning Model"
    )

    st.markdown(
        "[IEEE Access — Base Research Paper]"
        "(https://doi.org/10.1109/ACCESS.2024.3373467)"
    )
