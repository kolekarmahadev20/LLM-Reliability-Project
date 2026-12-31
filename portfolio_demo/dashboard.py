from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="LLM Reliability Dashboard",
    layout="wide"
)

# Project paths
project_dir = Path(__file__).parent.parent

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

# Load performance results
if not performance_path.exists():
    st.error("Performance results file not found.")
    st.stop()

data = pd.read_csv(performance_path)

# Heading
st.title("LLM Reliability Dashboard")
st.caption("MSc in Artificial Intelligence | National College of Ireland")
st.write("Compare LLM performance with and without RAG.")

# Model selector
model = st.sidebar.selectbox(
    "Select a model",
    data["Model"].tolist()
)

row = data[data["Model"] == model].iloc[0]

# Performance metrics
st.subheader("Model performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Without RAG",
    f"{row['No-RAG accuracy (%)']:.2f}%",
    border=True
)

col2.metric(
    "With RAG",
    f"{row['RAG accuracy (%)']:.2f}%",
    border=True
)

change = row["Accuracy change (percentage points)"]

col3.metric(
    "Accuracy change",
    f"{change:+.2f} pp",
    border=True
)

# Accuracy chart
st.subheader("Accuracy comparison")

chart = pd.DataFrame({
    "Method": ["Without RAG", "With RAG"],
    "Accuracy (%)": [
        row["No-RAG accuracy (%)"],
        row["RAG accuracy (%)"]
    ]
})

st.bar_chart(
    chart.set_index("Method"),
    alt=f"Accuracy of {model} with and without RAG"
)

# Response time
st.subheader("Average response time")

time1, time2 = st.columns(2)

time1.metric(
    "Without RAG",
    f"{row['No-RAG mean latency (s)']:.2f} s",
    border=True
)

time2.metric(
    "With RAG",
    f"{row['RAG mean latency (s)']:.2f} s",
    border=True
)

# Findings and explanations
st.divider()
st.subheader("Findings and explanations")

if change > 0:
    st.write(
        f"RAG increased accuracy for {model} "
        f"by {change:.2f} percentage points."
    )
elif change < 0:
    st.write(
        f"RAG decreased accuracy for {model} "
        f"by {abs(change):.2f} percentage points."
    )
else:
    st.write("Accuracy was unchanged with RAG.")

# Explain changes using actual paired results
if transition_path.exists():

    transitions = pd.read_csv(transition_path)
    selected = transitions[transitions["Model"] == model]

    if not selected.empty:

        result = selected.iloc[0]

        introduced = int(result["RAG introduced an error"])
        corrected = int(result["RAG corrected an error"])

        st.write(
            f"RAG introduced {introduced} errors and "
            f"corrected {corrected} errors."
        )

        st.write(
            f"The net change was {corrected - introduced:+d} "
            "correct answers across the paired questions."
        )

        st.bar_chart(
            pd.DataFrame({
                "Outcome": ["Errors introduced", "Errors corrected"],
                "Count": [introduced, corrected]
            }).set_index("Outcome"),
            alt="Errors introduced and corrected by RAG"
        )

else:
    st.info("Paired error summary is unavailable.")

# Statistical significance
p_value = row["Holm-adjusted p-value"]

if pd.notna(p_value):

    if p_value < 0.05:
        st.write(
            "The accuracy difference was statistically "
            "significant at the 0.05 threshold."
        )
    else:
        st.write(
            "The accuracy difference was not statistically "
            "significant at the 0.05 threshold."
        )

    st.caption(f"Holm-adjusted p-value: {p_value:.4g}")

# Explain latency
latency_change = (
    row["RAG mean latency (s)"]
    - row["No-RAG mean latency (s)"]
)

st.write(
    f"Average response time changed by "
    f"{latency_change:+.2f} seconds with RAG."
)

with st.expander("Possible reasons for these results"):

    st.write(
        "RAG provides retrieved passages to the model. "
        "Relevant passages may help the model answer correctly."
    )

    st.write(
        "Irrelevant or incomplete passages may confuse the model "
        "or influence it towards an incorrect answer."
    )

    st.write(
        "Retrieval, reranking and processing additional context "
        "may contribute to longer response times."
    )

    st.caption(
        "These are possible explanations. The measured results "
        "alone do not establish the cause of each error."
    )

# Model comparison
st.divider()
st.subheader("Compare all models")

comparison = data[[
    "Model",
    "No-RAG accuracy (%)",
    "RAG accuracy (%)",
    "Accuracy change (percentage points)",
    "No-RAG mean latency (s)",
    "RAG mean latency (s)"
]]

st.dataframe(
    comparison.round(2),
    hide_index=True,
    alt="Accuracy and latency comparison for all models"
)

# Error Explorer
st.divider()
st.subheader("Error Explorer")

if error_path.exists():

    error_data = pd.read_csv(
        error_path,
        dtype={"question_id": str},
        keep_default_na=False
    )

    method = st.selectbox(
        "Select evaluation method",
        ["No-RAG", "RAG"]
    )

    errors = error_data[
        (error_data["model"] == model)
        & (error_data["evaluation_method"] == method)
    ].reset_index(drop=True)

    st.metric("Incorrect predictions", len(errors))

    if not errors.empty:

        index = st.selectbox(
            "Select a question",
            range(len(errors)),
            format_func=lambda i: (
                f"Question {errors.iloc[i]['question_id']}"
            )
        )

        example = errors.iloc[index]

        with st.container(border=True):

            st.markdown("**Question**")
            st.text(str(example["question"]))

            st.markdown("**Correct answer**")
            st.text(str(example["correct_answer"]))

            st.markdown("**Expected option**")
            st.text(str(example["expected_answer"]))

            st.markdown("**Predicted option**")
            st.text(str(example["predicted_answer"]))

            st.markdown("**What happened**")
            st.text(str(example["error_transition"]))

        # Show retrieval assessments when available
        if method == "RAG" and assessment_path.exists():

            assessments = pd.read_csv(
                assessment_path,
                dtype={"question_id": str},
                keep_default_na=False
            )

            assessment = assessments[
                assessments["question_id"] == example["question_id"]
            ]

            if not assessment.empty:

                review = assessment.iloc[0]

                st.markdown("**Automated retrieval assessment**")

                st.write(
                    f"Context relevance: "
                    f"{review['retrieval_relevance']}"
                )

                st.write(
                    f"Context supports answer: "
                    f"{review['context_supports_answer']}"
                )

                st.text(str(review["retrieval_quality_notes"]))

                st.caption(
                    "This assessment describes the retrieved context "
                    "for the question. It does not prove why "
                    "the model chose its answer."
                )

        with st.expander("View raw model response"):
            st.text(str(example["raw_response"]))

    else:
        st.info("No incorrect predictions found for this selection.")

else:
    st.warning("Detailed error results file not found.")

# Project information
with st.expander("About this project"):

    st.write(
        "This project compares three large language models "
        "with and without Retrieval-Augmented Generation (RAG)."
    )

    st.write(
        "The evaluation examines accuracy, response time, "
        "statistical significance and error transitions."
    )