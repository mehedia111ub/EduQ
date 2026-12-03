# 🎓 EduQ — AI-Powered Learning and Assessment

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://eduq-ai.streamlit.app/)

EduQ is an AI-powered educational application that transforms uploaded learning materials into interactive multiple-choice assessments using Machine Learning, Retrieval-Augmented Generation (RAG) and Generative AI.

Developed as part of the CS5079 Applied Artificial Intelligence coursework.

## Key Features

- Multiple PDF document uploads.
- Automatic academic subject classification.
- Semantic retrieval using OpenAI embeddings and cosine similarity.
- Adaptive context retrieval and question generation.
- Five difficulty levels: Easy, Moderate, Hard, Extra Hard and Creative.
- Interactive Study Mode with immediate feedback.
- Timed and untimed Exam Mode.
- Automatic exam submission when the timer expires.
- Performance scoring and answer explanations.
- Source evidence and document references.
- Access-code protection.

## Supported Subjects

- Computer Science
- Mathematics
- Physics
- Biology
- Chemistry
- General/Mixed content through manual selection.

## System Architecture

```text
PDF Documents
      |
Text Extraction and Preprocessing
      |
Trained Subject Classifier
      |
Text Chunking
      |
OpenAI Embeddings
      |
Cosine Similarity and Adaptive Retrieval
      |
GPT-4o-mini Question Generation
      |
Question Validation and Replenishment
      |
Study Mode / Exam Mode
      |
Feedback, Results and Source Evidence
```

## Machine Learning

The subject classification model was trained using educational articles collected programmatically from Wikipedia through the MediaWiki API.

### Dataset

| Metric | Value |
|---|---:|
| Initially collected articles | 5,000 |
| Final cleaned articles | 4,480 |
| Total words in final dataset | 1,138,456 |
| Training samples | 3,584 |
| Independent test samples | 896 |
| Academic subject classes | 5 |

### Candidate Models

- Dummy Classifier
- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine

TF-IDF was used for feature extraction, with stratified five-fold cross-validation and hyperparameter tuning for model selection.

### Final Model Performance

The selected model was a Linear Support Vector Machine with C = 0.5.

| Evaluation metric | Result |
|---|---:|
| Cross-validation macro F1-score | 86.73% |
| Independent test accuracy | 88.06% |
| Independent test macro precision | 88.00% |
| Independent test macro recall | 87.99% |
| Independent test macro F1-score | 87.99% |
| Exported model size | 1.41 MB |

## Retrieval-Augmented Generation

EduQ uses OpenAI's text-embedding-3-small model to generate 1,536-dimensional document embeddings.

| Parameter | Configuration |
|---|---|
| Chunk size | 300 words |
| Chunk overlap | 50 words |
| Similarity metric | Cosine similarity |
| Retrieval strategy | Adaptive |
| Retrieved chunks | Up to 15 |
| Generation model | GPT-4o-mini |
| Maximum generation attempts | 3 |

Generated questions undergo structural validation, duplicate detection, source verification and evidence quotation matching. Correct answer positions are balanced before presenting the assessment.

## Technology Stack

- Python
- Streamlit
- Scikit-learn
- NumPy
- Pandas
- SciPy
- OpenAI API
- PyPDF
- Joblib
- Jupyter Notebook
- Matplotlib
- Seaborn

## Project Structure

```text
EduQ/
├── .streamlit/
│   └── config.toml
├── data/
├── evaluation/
├── models/
│   └── eduq_subject_classifier.joblib
├── notebooks/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── document_processor.py
│   ├── subject_classifier.py
│   ├── rag_service.py
│   └── question_generator.py
├── app.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Local Installation

Clone the repository:

```bash
git clone https://github.com/mehedia111ub/EduQ.git
cd EduQ
```

Install the required dependencies:


## Deployment

EduQ is deployed on Streamlit Community Cloud.

- **Live Application:** [Launch EduQ](https://eduq-ai.streamlit.app/)
- **Deployment Platform:** Streamlit Community Cloud
- **Python Runtime:** Python 3.11
- **GitHub Repository:** https://github.com/mehedia111ub/EduQ

The application is protected by a private access code.
Authorised users can obtain the access code from the project team.


