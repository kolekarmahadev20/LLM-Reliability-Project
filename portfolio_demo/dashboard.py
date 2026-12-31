from pathlib import Path
import pandas as pd
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="LLM Reliability Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROJECT DATA
# ==========================================

project_dir = Path(__file__).resolve().parent.parent

results_dir = (
    project_dir
    / "results"
    / "official_test_error_analysis"
)

summary_dir = results_dir / "final_consolidated_tables"

performance_path = summary_dir / "final_performance_comparison.csv"

transition_path = summary_dir / "final_error_transition_summary.csv"

error_path = (
    results_dir
    / "official_test_detailed_incorrect_predictions.csv"
)

assessment_path = (
    results_dir
    / "official_test_automated_retrieval_assessment.csv"
)

if not performance_path.exists():
    st.error("Performance results file not found.")
    st.stop()

data = pd.read_csv(performance_path)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header(
        "Research console",
        icon=":material/tune:"
    )

    st.caption("NCI | MSc Artificial Intelligence")

    st.divider()

    model = st.selectbox(
        "Select language model",
        data["Model"].tolist()
    )

    st.divider()

    st.markdown("**Project details**")

    st.write("LLM Reliability Evaluation")

    st.write("RAG vs No-RAG")

    st.divider()

    st.markdown("**Technologies**")

    st.write("Python")
    st.write("Streamlit")
    st.write("Pandas")
    st.write("Retrieval-Augmented Generation")

    st.divider()

    st.caption(
        "Select a model to update the Overview, "
        "Error Explorer and Findings tabs."
    )

row = data[data["Model"] == model].iloc[0]

change = row["Accuracy change (percentage points)"]

latency_change = (
    row["RAG mean latency (s)"]
    - row["No-RAG mean latency (s)"]
)

# ==========================================
# INTERACTIVE CHART FUNCTION
# ==========================================

def accuracy_chart(frame):

    chart_data = frame[[
        "Model",
        "No-RAG accuracy (%)",
        "RAG accuracy (%)"
    ]].copy()

    chart_data = chart_data.rename(columns={
        "No-RAG accuracy (%)": "Without RAG",
        "RAG accuracy (%)": "With RAG"
    })

    st.echarts_chart(
        {
            "tooltip": {
                "trigger": "axis"
            },
            "legend": {
                "bottom": 0
            },
            "grid": {
                "left": 35,
                "right": 20,
                "top": 30,
                "bottom": 60,
                "containLabel": True
            },
            "dataset": {
                "source": chart_data
            },
            "xAxis": {
                "type": "category"
            },
            "yAxis": {
                "type": "value",
                "min": 0,
                "max": 100,
                "name": "Accuracy (%)"
            },
            "series": [
                {
                    "type": "bar",
                    "name": "Without RAG",
                    "encode": {
                        "x": "Model",
                        "y": "Without RAG"
                    },
                    "barMaxWidth": 65
                },
                {
                    "type": "bar",
                    "name": "With RAG",
                    "encode": {
                        "x": "Model",
                        "y": "With RAG"
                    },
                    "barMaxWidth": 65
                }
            ]
        },
        height=340,
        alt="Accuracy with and without RAG for the displayed models"
    )

# ==========================================
# DASHBOARD HEADER
# ==========================================

st.badge(
    "MSc Research Project",
    color="violet",
    icon=":material/analytics:"
)

st.title("LLM Reliability Dashboard")

st.caption(
    "MSc Artificial Intelligence · "
    "National College of Ireland"
)

# ==========================================
# NAVIGATION TABS
# ==========================================

intro, overview, comparison, explorer, findings = st.tabs([
    ":material/home: Start here",
    ":material/dashboard: Overview",
    ":material/bar_chart: Model comparison",
    ":material/search: Error Explorer",
    ":material/lightbulb: Findings"
])

# ==========================================
# TAB 1 — START HERE
# ==========================================

with intro:

    st.space("small")

    st.header("About the project")

    st.write(
        "This research project investigates how "
        "Retrieval-Augmented Generation (RAG) affects "
        "the reliability of small large language models."
    )

    st.write(
        "The experiment compares Gemma, Llama and Qwen "
        "using accuracy, response time and error analysis."
    )

    # Project highlights

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Language models",
        len(data),
        border=True
    )

    c2.metric(
        "Evaluation methods",
        2,
        border=True
    )

    c3.metric(
        "Experiment",
        "RAG vs No-RAG",
        border=True
    )

    st.space("medium")

    # Research objective

    with st.container(border=True):

        st.subheader(
            "Research objective",
            icon=":material/target:"
        )

        st.write(
            "Does giving a language model access to "
            "retrieved information improve its accuracy?"
        )

        st.write(
            "The project also investigates whether "
            "retrieved context introduces new errors "
            "and increases response time."
        )

    # Explain RAG

    with st.container(border=True):

        st.subheader(
            "How RAG works",
            icon=":material/account_tree:"
        )

        st.markdown("""
        1. **Question** — The system receives a question.
        2. **Retrieval** — The system searches for relevant passages.
        3. **Generation** — The model receives the question and retrieved context.
        4. **Evaluation** — The generated answer is compared with the correct answer.
        """)

    # How to use the dashboard

    with st.container(border=True):

        st.subheader(
            "How to use this dashboard",
            icon=":material/touch_app:"
        )

        st.markdown("""
        **1. Select a model**

        Choose Gemma, Llama or Qwen from the sidebar.

        **2. Open Overview**

        Explore accuracy, response time and the effect of RAG.

        **3. Open Model comparison**

        Compare results across all three language models.

        **4. Open Error Explorer**

        Inspect incorrect predictions and individual model responses.

        **5. Open Findings**

        Read the research results, statistical significance
        and possible explanations.
        """)

    st.info(
        "This dashboard displays saved experimental results. "
        "The models do not need to run again when you "
        "change a selection."
    )

# ==========================================
# TAB 2 — OVERVIEW
# ==========================================

with overview:

    st.header("Performance overview")

    st.caption(f"Selected model · {model}")

    # KPI cards

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Without RAG",
        f"{row['No-RAG accuracy (%)']:.2f}%",
        border=True
    )

    c2.metric(
        "With RAG",
        f"{row['RAG accuracy (%)']:.2f}%",
        border=True
    )

    c3.metric(
        "Accuracy change",
        f"{change:+.2f} pp",
        border=True
    )

    c4.metric(
        "RAG response time",
        f"{row['RAG mean latency (s)']:.2f} s",
        border=True
    )

    st.space("small")

    # Accuracy chart

    with st.container(border=True):

        st.subheader("Accuracy comparison")

        accuracy_chart(
            data[data["Model"] == model]
        )

    # Response times

    with st.container(border=True):

        st.subheader("Response time")

        t1, t2 = st.columns(2)

        t1.metric(
            "Without RAG",
            f"{row['No-RAG mean latency (s)']:.2f} s"
        )

        t2.metric(
            "With RAG",
            f"{row['RAG mean latency (s)']:.2f} s",
            f"{latency_change:+.2f} s",
            delta_color="off"
        )

# ==========================================
# TAB 3 — MODEL COMPARISON
# ==========================================

with comparison:

    st.header("Model comparison")

    st.write(
        "Compare accuracy and response times "
        "across all evaluated models."
    )

    with st.container(border=True):

        st.subheader("Accuracy across models")

        accuracy_chart(data)

    st.subheader("Detailed results")

    comparison_data = data[[
        "Model",
        "No-RAG accuracy (%)",
        "RAG accuracy (%)",
        "Accuracy change (percentage points)",
        "No-RAG mean latency (s)",
        "RAG mean latency (s)"
    ]]

    st.dataframe(
        comparison_data.round(2),
        hide_index=True,
        width="stretch",
        alt="Accuracy and latency comparison for all models"
    )

# ==========================================
# TAB 4 — ERROR EXPLORER
# ==========================================

with explorer:

    st.header("Error Explorer")

    st.caption(
        f"Explore incorrect predictions for {model}."
    )

    if error_path.exists():

        errors_data = pd.read_csv(
            error_path,
            dtype={"question_id": str},
            keep_default_na=False
        )

        method = st.selectbox(
            "Evaluation method",
            ["No-RAG", "RAG"],
            key="error_method"
        )

        errors = errors_data[
            (errors_data["model"] == model)
            & (errors_data["evaluation_method"] == method)
        ].reset_index(drop=True)

        st.metric(
            "Incorrect predictions",
            len(errors),
            border=True
        )

        if not errors.empty:

            index = st.selectbox(
                "Choose a question",
                range(len(errors)),
                format_func=lambda i: (
                    f"Question {errors.iloc[i]['question_id']}"
                ),
                key=f"error_question_{model}_{method}"
            )

            example = errors.iloc[index]

            with st.container(border=True):

                st.subheader("Question details")

                st.text(str(example["question"]))

                st.divider()

                a, b = st.columns(2)

                with a:

                    st.markdown("**Correct answer**")

                    st.text(
                        str(example["correct_answer"])
                    )

                    st.caption(
                        f"Expected option: "
                        f"{example['expected_answer']}"
                    )

                with b:

                    st.markdown("**Predicted option**")

                    st.text(
                        str(example["predicted_answer"])
                    )

                st.markdown("**Error transition**")

                st.write(
                    example["error_transition"]
                )

            # Retrieval assessment

            if method == "RAG" and assessment_path.exists():

                assessments = pd.read_csv(
                    assessment_path,
                    dtype={"question_id": str},
                    keep_default_na=False
                )

                match = assessments[
                    assessments["question_id"]
                    == example["question_id"]
                ]

                if not match.empty:

                    review = match.iloc[0]

                    with st.container(border=True):

                        st.subheader(
                            "Retrieval assessment"
                        )

                        st.write(
                            f"Context relevance: "
                            f"{review['retrieval_relevance']}"
                        )

                        st.write(
                            f"Answer support: "
                            f"{review['context_supports_answer']}"
                        )

                        st.text(
                            str(review["retrieval_quality_notes"])
                        )

                        st.caption(
                            "This automated assessment describes "
                            "the retrieved context. It does not "
                            "establish why the model chose its answer."
                        )

            with st.expander("View raw model response"):

                st.text(
                    str(example["raw_response"])
                )

        else:

            st.info(
                "No incorrect predictions found "
                "for this selection."
            )

    else:

        st.warning(
            "Detailed error results file not found."
        )

# ==========================================
# TAB 5 — FINDINGS
# ==========================================

with findings:

    st.header("Research findings")

    st.caption(f"Results for {model}")

    # Accuracy interpretation

    with st.container(border=True):

        st.subheader("Accuracy impact")

        if change > 0:

            st.write(
                f"Accuracy increased by {change:.2f} "
                "percentage points with RAG."
            )

        elif change < 0:

            st.write(
                f"Accuracy decreased by {abs(change):.2f} "
                "percentage points with RAG."
            )

        else:

            st.write(
                "Accuracy was unchanged with RAG."
            )

    # Error transitions

    if transition_path.exists():

        transitions = pd.read_csv(transition_path)

        selected = transitions[
            transitions["Model"] == model
        ]

        if not selected.empty:

            result = selected.iloc[0]

            introduced = int(
                result["RAG introduced an error"]
            )

            corrected = int(
                result["RAG corrected an error"]
            )

            st.subheader("Error transitions")

            f1, f2, f3 = st.columns(3)

            f1.metric(
                "Errors introduced",
                introduced,
                border=True
            )

            f2.metric(
                "Errors corrected",
                corrected,
                border=True
            )

            f3.metric(
                "Net correct answers",
                f"{corrected - introduced:+d}",
                border=True
            )

            st.write(
                f"Across the paired questions, RAG corrected "
                f"{corrected} answers and introduced "
                f"{introduced} new errors."
            )

    # Statistical significance

    with st.container(border=True):

        st.subheader("Statistical significance")

        p_value = row["Holm-adjusted p-value"]

        if pd.notna(p_value):

            if p_value < 0.05:

                st.success(
                    "The accuracy difference was statistically "
                    "significant at the 0.05 threshold."
                )

            else:

                st.info(
                    "The accuracy difference was not statistically "
                    "significant at the 0.05 threshold."
                )

            st.caption(
                f"Holm-adjusted p-value: {p_value:.4g}"
            )

        else:

            st.info("Adjusted p-value unavailable.")

    # Possible explanations

    with st.container(border=True):

        st.subheader("Possible explanations")

        st.markdown("**Relevant context**")

        st.write(
            "Retrieved passages may provide information "
            "that helps the model answer correctly."
        )

        st.markdown("**Incomplete or irrelevant context**")

        st.write(
            "Retrieved passages may be incomplete or "
            "irrelevant and could influence the model "
            "towards an incorrect answer."
        )

        st.markdown("**Response time**")

        st.write(
            "Retrieval, reranking and processing additional "
            "context may contribute to longer response times."
        )

        st.caption(
            "These are possible explanations. The aggregate "
            "results alone cannot establish the cause of each error."
        )

    # Experiment information

    with st.expander("About the experiment"):

        st.write(
            "The experiment compares three language models "
            "with and without Retrieval-Augmented Generation."
        )

        st.write(
            "The dashboard displays saved experimental results. "
            "It does not run the models in real time."
        )

        st.write(
            "Evaluation includes accuracy, response time, "
            "statistical significance and error transitions."
        )