
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def test_comparison_chart():

    df = pd.DataFrame({
        "Model": [
            "V1 Initial",
            "V3 Frozen",
            "V6 No APSO",
            "V6 Final"
        ],
        "Accuracy": [
            79.5362,
            77.7626,
            80.0819,
            80.0819
        ],
        "Macro F1": [
            64.6735,
            60.0843,
            63.9805,
            64.1019
        ]
    })

    fig = px.bar(
        df,
        x="Model",
        y=["Accuracy", "Macro F1"],
        barmode="group",
        color_discrete_sequence=[
            "#168C91",
            "#91AEC0"
        ]
    )

    fig.update_layout(
        template="plotly_white",
        height=380,
        margin=dict(
            l=20, r=20,
            t=25, b=20
        ),
        yaxis_title="Score (%)",
        yaxis_range=[0, 100],
        xaxis_title=None,
        legend_title=None
    )

    return fig


def validation_evolution_chart():

    versions = [
        "V1", "V2", "V3",
        "V4", "V5",
        "V6 Pre-APSO",
        "V6 Final"
    ]

    accuracy = [
        80.764,
        80.764,
        82.2647,
        81.4461,
        79.2633,
        82.1282,
        82.5375
    ]

    macro_f1 = [
        64.0031,
        64.0031,
        66.3066,
        62.1547,
        61.5872,
        65.7345,
        66.8163
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=versions,
        y=accuracy,
        mode="lines+markers",
        name="Accuracy",
        line=dict(
            color="#168C91",
            width=3
        )
    ))

    fig.add_trace(go.Scatter(
        x=versions,
        y=macro_f1,
        mode="lines+markers",
        name="Macro F1",
        line=dict(
            color="#607FA1",
            width=3
        )
    ))

    fig.update_layout(
        template="plotly_white",
        height=380,
        margin=dict(
            l=20, r=20,
            t=25, b=20
        ),
        yaxis_title="Score (%)",
        yaxis_range=[55, 90]
    )

    return fig


def class_recall_chart():

    labels = [
        "No DR",
        "Mild",
        "Moderate",
        "Severe",
        "Proliferative"
    ]

    recall = [
        96.6759,
        47.2973,
        81.0,
        51.2821,
        35.5932
    ]

    fig = go.Figure(go.Bar(
        x=recall,
        y=labels,
        orientation="h",
        marker_color=[
            "#168C91",
            "#739B4B",
            "#C29A35",
            "#D47C35",
            "#B94D50"
        ],
        text=[
            f"{v:.2f}%"
            for v in recall
        ],
        textposition="outside"
    ))

    fig.update_layout(
        template="plotly_white",
        height=320,
        xaxis_range=[0, 110],
        xaxis_title="Test Recall (%)",
        yaxis=dict(
            autorange="reversed"
        ),
        margin=dict(
            l=20, r=20,
            t=20, b=20
        )
    )

    return fig


def feature_reduction_chart():

    fig = go.Figure(go.Pie(
        labels=[
            "GoogleNet Selected",
            "ResNet-50 Selected",
            "Removed Features"
        ],
        values=[516, 485, 999],
        hole=0.68,
        marker=dict(
            colors=[
                "#168C91",
                "#607FA1",
                "#DDE6ED"
            ]
        )
    ))

    fig.update_layout(
        template="plotly_white",
        height=330,
        margin=dict(
            l=10, r=10,
            t=10, b=10
        ),
        annotations=[
            dict(
                text="1,001<br>Features",
                x=0.5,
                y=0.5,
                showarrow=False,
                font_size=17
            )
        ]
    )

    return fig
