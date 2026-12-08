# LLM Performance and Reliability Analysis: No-RAG vs RAG Evaluation on SciQ

## 1. Project Overview

This project investigates the performance and reliability of three small, locally deployed Large Language Models (LLMs) on the SciQ multiple-choice question-answering dataset.

The study compares two experimental conditions:

- **No-RAG:** Models answer questions using their pretrained knowledge without additional retrieved context.
- **RAG (Retrieval-Augmented Generation):** Models receive relevant passages retrieved from an external knowledge corpus before generating their answers.

The primary objective is to evaluate whether Retrieval-Augmented Generation improves answer accuracy and reliability for smaller language models, while also examining its effect on response latency, prediction coverage and error patterns.

Three models are evaluated under identical test conditions, allowing a direct comparison of their performance across both experimental settings.

## 2. Research Objectives

The main objectives of this project are:

1. Evaluate the question-answering performance of three small LLMs on the SciQ dataset.
2. Compare model performance under No-RAG and RAG conditions.
3. Investigate how retrieved context affects answer accuracy.
4. Measure response latency and prediction coverage.
5. Analyse classification metrics, including precision, recall and F1-score.
6. Examine prediction changes between No-RAG and RAG using paired question-level comparisons.
7. Apply McNemar's statistical test and Holm correction to assess whether observed performance differences are statistically significant.
8. Investigate incorrect predictions, answer-position patterns and retrieval-context quality.
9. Establish a reproducible evaluation workflow using fixed experimental settings.

## 3. Models Evaluated

The following three locally deployed language models were selected:

| Model | Ollama Model Identifier |
|---|---|
| Gemma 3 1B | `gemma3:1b` |
| Llama 3.2 1B | `llama3.2:1b` |
| Qwen 2.5 1.5B | `qwen2.5:1.5b` |

All models were evaluated using Ollama.

The models were selected to investigate the capabilities of relatively small language models that can run locally without relying on paid external LLM APIs.

## 4. Dataset

### SciQ Dataset

The project uses the official test split of the SciQ dataset.

SciQ is a multiple-choice question-answering dataset containing science-related questions. Each question includes four answer options and an associated correct answer.

The original official test split contains 1,000 questions.

During preprocessing, nine questions containing duplicate answer options were excluded because they could introduce ambiguity into the multiple-choice evaluation.

The final evaluation dataset therefore contains **991 questions**.

### Dataset consistency

The same 991 questions were used for all six evaluation runs:

- Three models under No-RAG.
- Three models under RAG.

The option order was kept deterministic across experimental conditions to support paired comparisons.

## 5. Experimental Methodology

### 5.1 No-RAG Evaluation

In the No-RAG experiment, each model receives a question and its four answer options.

No external retrieval context is provided.

The model generates an answer, which is processed by the prediction parser and compared against the correct answer.

### 5.2 Retrieval-Augmented Generation (RAG)

The RAG pipeline retrieves relevant external passages and supplies them to the language model as additional context.

The retrieval workflow consists of:

1. Preparing the retrieval corpus.
2. Generating text embeddings.
3. Building a FAISS similarity-search index.
4. Retrieving the top five candidate passages for each question.
5. Reranking the retrieved passages.
6. Selecting the top three passages as context.
7. Supplying the question, answer options and retrieved context to the language model.
8. Recording the generated response and evaluation results.

### 5.3 Retrieval Components

| Component | Technology |
|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector search | FAISS |
| Reranking model | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Initial retrieval | Top 5 passages |
| Final context selection | Top 3 passages |

The retrieval corpus initially contained 10,295 passages.

An overlap check identified no exact question overlaps and two exact support overlaps with the official test set. Those two passages were excluded from the in-memory retrieval index.

The final filtered retrieval corpus contained **10,293 passages**.

The original retrieval artifacts were preserved.

### 5.4 Experimental Controls

The following settings were maintained:

- Temperature: `0`
- Random seed: `42`
- Identical test questions across both conditions.
- Deterministic answer-option ordering.
- Consistent answer parsing and evaluation logic.
- Three models evaluated separately under both conditions.

The RAG retrieval configuration was kept fixed rather than tuned against the official test results.

## 6. Evaluation Metrics

The project uses the following evaluation metrics.

| Metric | Purpose |
|---|---|
| Accuracy | Proportion of questions answered correctly |
| Precision | Proportion of predicted positive classifications that are correct |
| Recall | Proportion of actual positive classifications identified correctly |
| Macro F1-score | Harmonic mean of macro precision and macro recall |
| Balanced Accuracy | Average recall across classes |
| Mean Latency | Average response time per question |
| Median Latency | Median response time per question |
| Prediction Coverage | Proportion of questions for which a valid answer was parsed |

Confusion matrices were also generated to examine classification performance.

### Statistical Testing

McNemar's test was used to compare No-RAG and RAG predictions on the same questions.

This paired statistical test examines disagreements between the two experimental conditions.

Holm correction was applied to account for multiple statistical comparisons across the three models.

A significance threshold of 0.05 was used.

## 7. Results

### 7.1 No-RAG Results

| Model | Correct Answers | Total Questions | Accuracy |
|---|---:|---:|---:|
| Gemma 3 1B | 694 | 991 | 70.03% |
| Llama 3.2 1B | 706 | 991 | 71.24% |
| Qwen 2.5 1.5B | 871 | 991 | 87.89% |

Qwen 2.5 1.5B achieved the highest accuracy in the No-RAG experiment.

### 7.2 RAG Results

| Model | Correct Answers | Total Questions | Accuracy |
|---|---:|---:|---:|
| Gemma 3 1B | 669 | 991 | 67.51% |
| Llama 3.2 1B | 590 | 991 | 59.54% |
| Qwen 2.5 1.5B | 884 | 991 | 89.20% |

Qwen 2.5 1.5B also achieved the highest accuracy under RAG.

### 7.3 No-RAG vs RAG Comparison

| Model | No-RAG Accuracy | RAG Accuracy | Change |
|---|---:|---:|---:|
| Gemma 3 1B | 70.03% | 67.51% | -2.52 percentage points |
| Llama 3.2 1B | 71.24% | 59.54% | -11.71 percentage points |
| Qwen 2.5 1.5B | 87.89% | 89.20% | +1.31 percentage points |

The results show that RAG did not improve accuracy consistently across all three models.

Qwen 2.5 1.5B showed a modest improvement, while Gemma 3 1B and Llama 3.2 1B achieved lower accuracy when supplied with retrieved context.

### 7.4 Statistical Significance

The paired McNemar tests, followed by Holm correction, produced the following findings:

| Model | McNemar p-value | Holm-adjusted p-value | Significant at 0.05? |
|---|---:|---:|---|
| Gemma 3 1B | 0.125028 | 0.250055 | No |
| Llama 3.2 1B | 1.773545 × 10⁻¹¹ | 5.320635 × 10⁻¹¹ | Yes |
| Qwen 2.5 1.5B | 0.213153 | 0.250055 | No |

The accuracy decrease observed for Llama 3.2 1B under RAG was statistically significant after Holm correction.

The changes observed for Gemma 3 1B and Qwen 2.5 1.5B were not statistically significant at the 0.05 level.

### 7.5 Main Findings

The experiments indicate that:

- Qwen 2.5 1.5B achieved the strongest accuracy in both experimental conditions.
- RAG did not provide a consistent improvement across models.
- Llama 3.2 1B experienced the largest accuracy decrease under RAG.
- Qwen 2.5 1.5B achieved a small accuracy improvement under RAG, but this difference was not statistically significant.
- RAG increased response latency for all three models.
- The effect of retrieved context appears to depend on the language model and its ability to use additional information.

These findings suggest that adding retrieved context does not automatically improve the performance of smaller language models.

## 8. Error Analysis

A question-level error analysis was performed to understand how predictions changed between No-RAG and RAG.

Each model's predictions were categorised into four groups:

- Both conditions correct.
- No-RAG correct and RAG incorrect.
- No-RAG incorrect and RAG correct.
- Both conditions incorrect.

### Prediction Transitions

| Model | Both Correct | RAG Introduced Error | RAG Corrected Error | Both Incorrect |
|---|---:|---:|---:|---:|
| Gemma 3 1B | 559 | 135 | 110 | 187 |
| Llama 3.2 1B | 498 | 208 | 92 | 193 |
| Qwen 2.5 1.5B | 831 | 40 | 53 | 67 |

The analysis shows that Qwen 2.5 1.5B corrected more errors than it introduced, whereas Gemma 3 1B and Llama 3.2 1B introduced more errors than they corrected.

Llama 3.2 1B demonstrated the largest negative change in prediction transitions.

### Additional Error Analysis

The project also examined:

- Incorrect prediction records.
- Parsed and unparsed model responses.
- Answer-option position accuracy.
- Similarity between retrieved context and questions.
- Similarity between retrieved context and correct answers.
- Changes in predictions between experimental conditions.

Answer-position findings are treated as observational associations rather than proof of answer-position bias.

## 9. Prediction Coverage and Parsing

The answer parser extracts the first recognised multiple-choice option letter (A–D) from the model response.

All 991 No-RAG predictions per model were successfully parsed.

For RAG:

- Gemma 3 1B: 991/991 parsed.
- Llama 3.2 1B: 987/991 parsed.
- Qwen 2.5 1.5B: 991/991 parsed.

Four Llama RAG responses could not be mapped to an answer option. These were retained in the raw results and counted as incorrect in the primary accuracy calculation.

Prediction coverage was therefore 99.60% for Llama RAG and 100% for the other five model-condition combinations.

## 10. Reproducibility

The project includes a reproducibility and validation workflow to check the consistency and integrity of the final experimental artifacts.

Validation covered:

- Existence of the required official datasets and result files.
- Expected row counts.
- Unique question identifiers.
- Duplicate-record checks.
- Required result columns.
- Matching question IDs across No-RAG and RAG.
- Consistency of expected answers.
- Classification result counts.
- CSV readability.
- Final Excel workbook sheets and row counts.
- Availability of the final chart files.

All 16 required official dataset, result and analysis CSV files were found during the final file check.

Each of the six model-condition result files contained 991 rows and 991 unique question IDs.

## 11. Project Structure

The following is a high-level representation of the project organisation. Refer to the actual repository for the complete file listing.

```text
LLM_Reliability_Project/
│
├── data/
│   └── raw/
│       └── sciq_official_test.csv
│
├── notebooks/
│   └── 06_final_analysis.ipynb
│
├── results/
│   ├── test_set/
│   │   ├── No-RAG model result CSV files
│   │   └── rag/
│   │       ├── official_test_retrieval_top5.csv
│   │       ├── official_test_rag_context_top3.csv
│   │       ├── RAG model result CSV files
│   │       ├── comparison summary CSV files
│   │       └── charts/
│   │
│   └── official_test_error_analysis/
│       └── final_consolidated_tables/
│           ├── final_performance_comparison.csv
│           ├── final_classification_metrics.csv
│           ├── final_error_transition_summary.csv
│           └── final_consolidated_results.xlsx
│
└── README.md
```

## 12. Technologies and Libraries

The project uses the following tools and technologies:

- Python
- Ollama
- Pandas
- NumPy
- Scikit-learn
- Sentence Transformers
- FAISS
- Cross-Encoder reranking
- Matplotlib
- Seaborn
- Jupyter Notebook
- OpenPyXL

The experiments were conducted on a Windows 11 CPU environment.

## 13. Running the Project

### Prerequisites

Install the required software:

- Python 3.12
- Ollama
- Jupyter Notebook or JupyterLab

Download the three models using Ollama:

```bash
ollama pull gemma3:1b
ollama pull llama3.2:1b
ollama pull qwen2.5:1.5b
```

Install the Python packages used by the project:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
pip install sentence-transformers faiss-cpu
pip install openpyxl jupyter
```

Start Jupyter:

```bash
jupyter notebook
```

Open the project notebooks and follow their execution order.

**Note:** The commands above install the principal libraries used in the project. If the repository contains an environment or requirements file, use that file as the authoritative dependency specification. The exact notebook execution order should follow the notebooks included in the repository.

## 14. Limitations

The study has several limitations:

1. **Dataset scope:** Evaluation was conducted using the SciQ official test split, so the results should not automatically be generalised to other domains or datasets.
2. **Model selection:** Only three relatively small language models were evaluated.
3. **Hardware constraints:** Experiments were conducted in a CPU environment, which influenced inference time.
4. **Retrieval configuration:** A fixed retrieval configuration was used, and alternative retrieval settings were not exhaustively compared.
5. **Retrieval quality assessment:** The retrieval-quality audit was exploratory and based on a limited sample. It was not a comprehensive human-annotated relevance evaluation.
6. **Answer parsing:** The parser relies on identifying an A–D option letter. Some valid explanations without an explicit option letter may remain unparsed.
7. **Repeated-run consistency:** Repeated-run consistency experiments were not conducted.
8. **Answer-position analysis:** The answer-position analysis was observational. A controlled shuffled-option experiment was not performed.
9. **Statistical testing:** Statistical comparisons were performed on paired predictions from the same test questions; findings are specific to the evaluated dataset and experimental setup.

## 15. Future Improvements

Potential future extensions include:

- Evaluating additional language models of different sizes.
- Testing the system on other scientific and general knowledge datasets.
- Experimenting with different embedding and reranking models.
- Comparing different retrieval depths and context-selection strategies.
- Conducting human-annotated retrieval relevance evaluations.
- Running repeated experiments to measure consistency.
- Conducting controlled answer-option shuffling experiments.
- Investigating confidence calibration and uncertainty estimation.
- Exploring ways to reduce RAG inference latency.
- Examining why different language models respond differently to retrieved context.

## 16. Conclusion

This project provides a comparative evaluation of three small language models under No-RAG and Retrieval-Augmented Generation conditions using the SciQ official test dataset.

The results demonstrate that RAG does not necessarily improve multiple-choice question-answering accuracy for every model. Qwen 2.5 1.5B achieved the strongest overall accuracy and showed a small improvement under RAG. Gemma 3 1B and Llama 3.2 1B experienced accuracy decreases, with the Llama decrease being statistically significant after Holm correction.

The findings highlight the importance of evaluating retrieval-augmented systems at the model level rather than assuming that additional context will always improve performance.

Overall, the project provides an experimental framework for examining the performance, latency, prediction coverage and reliability of smaller locally deployed language models.

---

**Project:** LLM Performance and Reliability Analysis  
**Dataset:** SciQ Official Test Split  
**Evaluation Conditions:** No-RAG and Retrieval-Augmented Generation  
**Models:** Gemma 3 1B, Llama 3.2 1B and Qwen 2.5 1.5B  
**Final Evaluation Size:** 991 questions