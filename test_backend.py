import json
import time

from src.document_processor import extract_document
from src.subject_classifier import classify_subject
from src.rag_service import chunk_text, generate_embeddings
from src.question_generator import generate_questions


# Sample educational document
sample_text = """
Machine learning is a branch of artificial intelligence
that enables computers to learn patterns from data.

Supervised learning uses labelled training data to learn
relationships between inputs and outputs. Classification
predicts discrete categories, while regression predicts
continuous numerical values.

Unsupervised learning identifies patterns in unlabelled
data. Clustering groups similar observations together.

Training data is used to fit a machine learning model.
Validation data helps select model settings, while test
data evaluates performance on unseen examples.

Overfitting occurs when a model learns the training data
too closely and performs poorly on unseen data.
Regularisation can help reduce overfitting.

Accuracy measures the proportion of correct predictions.
Precision measures the proportion of predicted positive
instances that are actually positive. Recall measures
the proportion of actual positive instances that are
correctly identified.

The F1-score is the harmonic mean of precision and recall.
"""

start_time = time.perf_counter()

# Step 1: Document extraction
text = extract_document(
    "machine_learning.txt",
    sample_text.encode("utf-8")
)

print("Document extraction: SUCCESS")
print("Word count:", len(text.split()))

# Step 2: Subject classification
subject = classify_subject(text)

print("\nPredicted subject:", subject)

# Step 3: Text chunking
chunks = chunk_text(text)

print("Total chunks:", len(chunks))

# Step 4: Embedding generation
embeddings = generate_embeddings(chunks)

print("Embedding shape:", embeddings.shape)

# Step 5: Question generation and validation
questions = generate_questions(
    chunks=chunks,
    embeddings=embeddings,
    subject=subject,
    difficulty="Moderate",
    num_questions=5
)

print("\nRequested questions: 5")
print("Valid questions generated:", len(questions))

# Step 6: Display generated questions
for index, question in enumerate(questions, start=1):

    print(f"\nQuestion {index}: {question['question']}")

    for option_index, option in enumerate(question["options"]):
        print(f"  {chr(65 + option_index)}. {option}")

    correct_answer = question["options"][
        question["correct_index"]
    ]

    print("Correct answer:", correct_answer)
    print("Explanation:", question["explanation"])
    print("Source chunk:", question["source_chunk_id"])
    print("Evidence:", question["evidence"])

# Step 7: Record processing time
elapsed_time = time.perf_counter() - start_time

print(f"\nTotal processing time: {elapsed_time:.2f} seconds")

# Step 8: Save test results for academic evaluation
results = {
    "predicted_subject": subject,
    "difficulty": "Moderate",
    "requested_questions": 5,
    "valid_questions": len(questions),
    "total_chunks": len(chunks),
    "embedding_dimensions": embeddings.shape[1],
    "processing_time_seconds": round(elapsed_time, 4),
    "questions": questions
}

with open(
    "evaluation/backend_test_results.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print("Test results saved successfully.")