
import streamlit as st

from pathlib import Path
from html import escape


ROOT = Path(__file__).resolve().parents[1]

LABELS = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative"
]

COLORS = [
    "#168C91",
    "#739B4B",
    "#C29A35",
    "#D47C35",
    "#B94D50"
]


def load_css():

    css = ROOT / "assets/styles.css"

    if css.is_file():

        st.markdown(
            f"<style>{css.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True
        )


def hero(title, subtitle, eyebrow="RETINAAI RESEARCH"):

    html = (
        '<div class="retina-hero">'
        f'<div class="hero-eyebrow">{escape(eyebrow)}</div>'
        f'<h1>{escape(title)}</h1>'
        f'<p>{escape(subtitle)}</p>'
        '</div>'
    )

    st.markdown(html, unsafe_allow_html=True)


def section_header(title, description=None):

    st.subheader(title)

    if description:
        st.caption(description)


def metric_cards():

    a, b, c, d = st.columns(4)

    a.metric(
        "Five-Class Test Accuracy",
        "80.08%"
    )

    b.metric(
        "Any DR Detection",
        "95.77%"
    )

    c.metric(
        "Feature Reduction",
        "49.95%"
    )

    d.metric(
        "Test QWK",
        "0.8388"
    )


def severity_card(grade, version="V6"):

    grade = int(grade)

    if grade not in range(5):
        raise ValueError("Invalid severity grade")

    color = COLORS[grade]

    html = (
        f'<div class="prediction-card" '
        f'style="border-left: 6px solid {color};">'
        f'<div class="prediction-caption">'
        f'{escape(version)} MODEL OUTPUT'
        '</div>'
        f'<h2 style="color:{color};">'
        f'Grade {grade} - {LABELS[grade]}'
        '</h2>'
        '<p>Experimental severity prediction</p>'
        '</div>'
    )

    st.markdown(html, unsafe_allow_html=True)


def research_disclaimer():

    st.warning(
        "RetinaAI is an academic research prototype. "
        "Its outputs are not medical diagnoses and "
        "must not be used for treatment decisions."
    )


def footer():

    html = (
        '<div class="retina-footer">'
        '<strong>RetinaAI</strong>'
        ' &nbsp; | &nbsp; '
        'Hybrid Deep Learning Research Project'
        '<br>'
        'GoogleNet + ResNet-50 + APSO + RBF SVM'
        '</div>'
    )

    st.markdown(html, unsafe_allow_html=True)
