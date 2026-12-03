import hashlib
import json
import time
import math
import os
import hmac
import streamlit as st

from src.config import (
    SUPPORTED_FILE_TYPES,
    MAX_FILE_SIZE_MB,
    MAX_DOCUMENTS,
    MAX_TOTAL_WORDS,
    DIFFICULTY_LEVELS,
    MIN_QUESTIONS,
    MAX_QUESTIONS
)

from src.document_processor import extract_document

from src.subject_classifier import (
    classify_subject,
    get_supported_subjects
)

from src.rag_service import (
    chunk_text,
    generate_embeddings
)

from src.question_generator import generate_questions


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="EduQ | AI-Powered Learning",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# APPLICATION ACCESS CONTROL
# ==================================================

def require_access():
    """Protect EduQ from unauthorised API usage."""
    access_code = os.getenv("EDUQ_ACCESS_CODE", "")
    if not access_code:
        st.error("Application access code is not configured.")
        st.stop()
    if st.session_state.get("access_granted", False):
        return
    st.title("🎓 EduQ")
    st.subheader("AI-Powered Learning and Assessment")
    st.info("Please enter the access code to use EduQ.")
    with st.form("eduq_access_form"):
        entered_code = st.text_input(
            "Access code",
            type="password"
        )
        submitted = st.form_submit_button(
            "Unlock EduQ",
            width="stretch"
        )
    if submitted:
        if hmac.compare_digest(
            entered_code.encode("utf-8"),
            access_code.encode("utf-8")
        ):
            st.session_state["access_granted"] = True
            st.rerun()
        else:
            st.error("Incorrect access code.")
    st.stop()
require_access()


# ==================================================
# 2. SESSION STATE INITIALISATION
# ==================================================

default_state = {
    "document_name": None,
    "documents": [],
    "chunk_sources": [],
    "document_text": None,
    "document_hash": None,
    "chunks": [],
    "embeddings": None,
    "predicted_subject": None,
    "questions": [],
    "quiz_settings": {},
    "quiz_id": 0,
    "exam_answers": {},
    "exam_submitted": False,
    "exam_started": False,
    "exam_start_time": None,
    "exam_deadline": None,
    "exam_end_time": None,
    "exam_auto_submitted": False,
    "current_question_index": 0,
    "upload_key": 0,
}

for key, value in default_state.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def reset_exam_state():
    """Reset all exam-related session variables."""

    st.session_state.exam_answers = {}
    st.session_state.exam_submitted = False
    st.session_state.exam_started = False
    st.session_state.exam_start_time = None
    st.session_state.exam_deadline = None
    st.session_state.exam_end_time = None
    st.session_state.exam_auto_submitted = False
    st.session_state.current_question_index = 0


def clear_document_state():
    """Clear processed documents, quiz and exam data."""

    st.session_state.document_name = None
    st.session_state.documents = []
    st.session_state.chunk_sources = []
    st.session_state.document_text = None
    st.session_state.document_hash = None
    st.session_state.predicted_subject = None
    st.session_state.chunks = []
    st.session_state.embeddings = None

    st.session_state.questions = []
    st.session_state.quiz_settings = {}

    # Remove previous Study Mode results
    for key in list(st.session_state.keys()):
        if key.startswith("study_results_"):
            del st.session_state[key]

    reset_exam_state()

    st.session_state.quiz_id += 1


def show_question_source(question):
    """Map the global RAG chunk ID to its original PDF."""

    chunk_id = question["source_chunk_id"]

    sources = st.session_state.chunk_sources

    if 1 <= chunk_id <= len(sources):

        source = sources[chunk_id - 1]

        st.caption(
            f"Source: PDF {source['document_number']} — "
            f"{source['filename']} | "
            f"Local Chunk {source['local_chunk']} | "
            f"Global Chunk {chunk_id}"
        )

    else:

        st.caption(
            f"Source: Document Chunk {chunk_id}"
        )


def is_exam_active():
    """Check whether an exam is currently running."""

    return (
        st.session_state.exam_started
        and not st.session_state.exam_submitted
    )


def start_exam():
    """Start the exam and initialise its deadline."""

    if st.session_state.exam_started:
        return

    settings = st.session_state.quiz_settings

    st.session_state.exam_started = True

    st.session_state.exam_start_time = time.monotonic()

    if settings["timed_exam"]:

        duration_seconds = (
            settings["exam_duration"] * 60
        )

        st.session_state.exam_deadline = (
            st.session_state.exam_start_time
            + duration_seconds
        )

    else:

        st.session_state.exam_deadline = None


def get_remaining_seconds():
    """Calculate remaining time using the exam deadline."""

    deadline = st.session_state.exam_deadline

    if deadline is None:
        return None

    return max(
        0,
        math.ceil(deadline - time.monotonic())
    )


def format_time(seconds):
    """Convert seconds into HH:MM:SS or MM:SS."""

    seconds = max(0, int(seconds))

    hours, remainder = divmod(seconds, 3600)

    minutes, seconds = divmod(remainder, 60)

    if hours > 0:

        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{seconds:02d}"
        )

    return f"{minutes:02d}:{seconds:02d}"


def submit_exam(auto_submit=False):
    """Finalise the exam and lock submitted answers."""

    if not is_exam_active():
        return

    end_time = time.monotonic()

    if auto_submit:

        deadline = st.session_state.exam_deadline

        if deadline is not None:

            end_time = min(
                end_time,
                deadline
            )

    st.session_state.exam_end_time = end_time

    st.session_state.exam_submitted = True

    st.session_state.exam_auto_submitted = auto_submit


def check_exam_expiry():
    """Automatically submit an expired timed exam."""

    if is_exam_active():

        deadline = st.session_state.exam_deadline

        if deadline is not None:

            if time.monotonic() >= deadline:

                submit_exam(auto_submit=True)

                return True

    return False


# ==================================================
# 4. APPLICATION HEADER
# ==================================================

st.title("🎓 EduQ")

st.subheader(
    "AI-Powered Question Generation and Assessment"
)

st.caption(
    "Transform educational documents into personalised "
    "quizzes using Machine Learning and Generative AI."
)

st.divider()

# Check expiry during normal application reruns
check_exam_expiry()

exam_active = is_exam_active()


# ==================================================
# 5. SIDEBAR AND DOCUMENT UPLOAD
# ==================================================

with st.sidebar:

    st.header("📄 Document Upload")

    uploaded_files = st.file_uploader(
        "Upload educational PDFs",
        type=SUPPORTED_FILE_TYPES,
        accept_multiple_files=True,
        key=f"eduq_pdf_uploads_{st.session_state.upload_key}",
        disabled=exam_active,
        help=(
            "PDF files only. "
            f"Maximum {MAX_DOCUMENTS} documents. "
            f"Maximum {MAX_FILE_SIZE_MB} MB per document."
        )
    )

    upload_error = None

    # Validate maximum number of documents
    if len(uploaded_files) > MAX_DOCUMENTS:

        upload_error = (
            f"You can upload a maximum of "
            f"{MAX_DOCUMENTS} PDF documents."
        )

    # Validate individual file sizes
    elif any(
        uploaded_file.size > MAX_FILE_SIZE_MB * 1024**2
        for uploaded_file in uploaded_files
    ):

        upload_error = (
            f"Each PDF must be no larger than "
            f"{MAX_FILE_SIZE_MB} MB."
        )

    if upload_error:

        st.error(upload_error)

    st.caption(
        f"{len(uploaded_files)} of "
        f"{MAX_DOCUMENTS} PDF documents selected."
    )

    st.caption(
        "Upload readable educational notes, articles, "
        "lecture slides or study materials."
    )

    process_button = st.button(
        "Process Documents",
        type="primary",
        width="stretch",
        disabled=(
            not uploaded_files
            or bool(upload_error)
            or exam_active
        )
    )


    # Clear all uploaded documents and assessment data
    clear_button = st.button(
        "🗑️ Clear All",
        width="stretch",
        disabled=(
            exam_active
            or (
                not uploaded_files
                and st.session_state.document_text is None
            )
        ),
        help=(
            "Remove all uploaded documents, generated "
            "questions, study progress and exam results."
        )
    )

    if clear_button:
        clear_document_state()
        st.session_state.upload_key += 1
        st.rerun()


    st.caption(
        f"Maximum combined document length: "
        f"{MAX_TOTAL_WORDS:,} words."
    )

    st.caption(
        "Document text is sent to the OpenAI API "
        "for embeddings and question generation. "
        "Avoid uploading confidential information."
    )

    if exam_active:

        st.warning(
            "Document processing is disabled "
            "while an exam is in progress."
        )

    st.divider()

    st.header("About EduQ")

    st.write(
        "EduQ combines a trained machine learning "
        "classifier with Retrieval-Augmented "
        "Generation (RAG) to create educational "
        "questions from uploaded documents."
    )

    st.caption(
        "Machine Learning: TF-IDF + Linear SVM"
    )

    st.caption(
        "Generative AI: GPT-4o-mini"
    )

    st.caption(
        "Retrieval: Semantic embeddings "
        "and cosine similarity"
    )

    st.caption(
        "Currently supported format: PDF"
    )


# ==================================================
# 6. MULTIPLE DOCUMENT PROCESSING
# ==================================================

# Create a unique fingerprint for the selected
# collection of documents.
#
# Both filenames and file contents are included.
# Sorting makes the fingerprint independent
# of the order in which files were uploaded.

collection_hash = None

if (
    uploaded_files
    and not upload_error
    and not exam_active
):

    manifest = sorted(
        (
            uploaded_file.name,
            hashlib.sha256(
                uploaded_file.getbuffer()
            ).hexdigest()
        )
        for uploaded_file in uploaded_files
    )

    collection_hash = hashlib.sha256(
        json.dumps(
            manifest,
            ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


# Automatically clear previous document data,
# generated questions and exam results whenever
# the selected document collection changes.

if (
    not is_exam_active()
    and st.session_state.document_text is not None
    and collection_hash != st.session_state.document_hash
):

    clear_document_state()


# Process the selected PDF collection
if (
    process_button
    and collection_hash
    and not is_exam_active()
):

    try:

        if collection_hash == st.session_state.document_hash:

            st.info(
                "These documents are already processed."
            )

        else:

            with st.spinner(
                "Processing educational PDF documents..."
            ):

                documents = []

                chunks = []

                chunk_sources = []

                total_words = 0

                seen_hashes = set()

                # ----------------------------------
                # 6.1 Extract individual documents
                # ----------------------------------

                for document_number, uploaded_file in enumerate(
                    uploaded_files,
                    start=1
                ):

                    file_bytes = uploaded_file.getvalue()

                    content_hash = hashlib.sha256(
                        file_bytes
                    ).hexdigest()

                    # Prevent duplicate PDF content
                    if content_hash in seen_hashes:

                        raise ValueError(
                            f"Duplicate PDF detected: "
                            f"{uploaded_file.name}. "
                            "Please remove duplicate documents."
                        )

                    seen_hashes.add(content_hash)

                    # Extract and preprocess PDF text
                    try:

                        text = extract_document(
                            uploaded_file.name,
                            file_bytes
                        )

                    except Exception as error:

                        raise ValueError(
                            f"Unable to extract readable text "
                            f"from '{uploaded_file.name}'. "
                            "Please upload a readable, "
                            "unencrypted PDF."
                        ) from error

                    word_count = len(text.split())

                    total_words += word_count

                    # Validate combined document length
                    if total_words > MAX_TOTAL_WORDS:

                        raise ValueError(
                            "The combined document collection "
                            f"exceeds the {MAX_TOTAL_WORDS:,}-word "
                            "limit. Please remove some documents."
                        )

                    # ----------------------------------
                    # 6.2 Document-aware chunking
                    # ----------------------------------

                    document_chunks = chunk_text(text)

                    # Preserve original document metadata
                    documents.append({
                        "document_number": document_number,
                        "filename": uploaded_file.name,
                        "text": text,
                        "word_count": word_count,
                        "chunk_count": len(document_chunks)
                    })

                    # Preserve individual PDF boundaries
                    for local_chunk_id, chunk in enumerate(
                        document_chunks,
                        start=1
                    ):

                        chunks.append(chunk)

                        chunk_sources.append({
                            "document_number": document_number,
                            "filename": uploaded_file.name,
                            "local_chunk": local_chunk_id
                        })

                if not chunks:

                    raise ValueError(
                        "No readable educational content "
                        "was found in the uploaded documents."
                    )

                # ----------------------------------
                # 6.3 Combine document text
                # ----------------------------------

                combined_text = "\n\n".join(
                    document["text"]
                    for document in documents
                )

                # ----------------------------------
                # 6.4 Predict educational subject
                # ----------------------------------

                subject = classify_subject(
                    combined_text
                )

                # ----------------------------------
                # 6.5 Generate semantic embeddings
                # ----------------------------------

                embeddings = generate_embeddings(
                    chunks
                )

                # ----------------------------------
                # 6.6 Save processed document data
                # ----------------------------------

                st.session_state.document_name = (
                    ", ".join(
                        document["filename"]
                        for document in documents
                    )
                )

                st.session_state.documents = documents

                st.session_state.document_text = combined_text

                st.session_state.document_hash = collection_hash

                st.session_state.predicted_subject = subject

                st.session_state.chunks = chunks

                st.session_state.chunk_sources = chunk_sources

                st.session_state.embeddings = embeddings

                # Clear previous quiz and exam state
                st.session_state.questions = []

                st.session_state.quiz_settings = {}

                reset_exam_state()

                st.session_state.quiz_id += 1

            st.success(
                f"{len(documents)} PDF document(s) "
                "processed successfully!"
            )

        # End document processing

    except ValueError as error:

        st.error(str(error))

    except Exception:

        st.error(
            "Document processing failed. "
            "Please check the uploaded documents "
            "and API configuration."
        )


# ==================================================
# 7. DOCUMENT OVERVIEW
# ==================================================

if st.session_state.document_text is not None:

    st.header("📊 Document Overview")

    documents = st.session_state.documents

    st.write(
        f"**Processed Documents:** {len(documents)}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Detected Subject",
        st.session_state.predicted_subject
    )

    col2.metric(
        "Total Words",
        f"{len(st.session_state.document_text.split()):,}"
    )

    col3.metric(
        "Document Chunks",
        len(st.session_state.chunks)
    )

    col4.metric(
        "Embedding Dimensions",
        st.session_state.embeddings.shape[1]
    )

    # Display processed document information
    st.subheader("📚 Processed PDF Documents")

    document_summary = [
        {
            "No.": document["document_number"],
            "Document": document["filename"],
            "Words": document["word_count"],
            "Chunks": document["chunk_count"]
        }
        for document in documents
    ]

    st.dataframe(
        document_summary,
        hide_index=True,
        width="stretch"
    )

    # Hide extracted text during an active exam
    if not is_exam_active():

        with st.expander(
            "Preview Extracted Text"
        ):

            for document in documents:

                st.markdown(
                    f"**PDF {document['document_number']}: "
                    f"{document['filename']}**"
                )

                st.caption(
                    f"{document['word_count']:,} words | "
                    f"{document['chunk_count']} chunks"
                )

                st.text(
                    document["text"][:3000]
                )

                if len(document["text"]) > 3000:

                    st.caption(
                        "Preview limited to the "
                        "first 3,000 characters."
                    )

                st.divider()

    st.divider()

else:

    st.info(
        "Upload and process one or more educational "
        "PDF documents using the sidebar to get started."
    )


# ==================================================
# 8. QUIZ CONFIGURATION
# ==================================================

if st.session_state.document_text is not None:

    st.header("⚙️ Quiz Configuration")

    exam_active = is_exam_active()

    supported_subjects = (
        get_supported_subjects()
        + ["General/Mixed"]
    )

    detected_subject = (
        st.session_state.predicted_subject
    )

    col1, col2 = st.columns(2)

    with col1:

        selected_subject = st.selectbox(
            "Subject",
            options=supported_subjects,
            index=supported_subjects.index(
                detected_subject
            ),
            key=(
                f"subject_"
                f"{st.session_state.document_hash}"
            ),
            disabled=exam_active,
            help=(
                "Automatically detected subject based "
                "on the combined document content. "
                "You can change it manually."
            )
        )

        difficulty = st.selectbox(
            "Difficulty Level",
            options=DIFFICULTY_LEVELS,
            index=1,
            disabled=exam_active
        )

    with col2:

        num_questions = st.slider(
            "Number of Questions",
            min_value=MIN_QUESTIONS,
            max_value=MAX_QUESTIONS,
            value=5,
            disabled=exam_active
        )

        quiz_mode = st.radio(
            "Learning Mode",
            options=[
                "Study Mode",
                "Exam Mode"
            ],
            horizontal=True,
            disabled=exam_active
        )

    # ----------------------------------------------
    # Exam duration configuration
    # ----------------------------------------------

    timed_exam = False

    exam_duration = num_questions

    if quiz_mode == "Exam Mode":

        timed_exam = st.checkbox(
            "Enable Exam Timer",
            value=True,
            disabled=exam_active
        )

        if timed_exam:

            exam_duration = st.number_input(
                "Exam Duration (Minutes)",
                min_value=1,
                max_value=120,
                value=num_questions,
                step=1,
                key=f"exam_duration_{num_questions}",
                disabled=exam_active,
                help=(
                    "Choose your preferred "
                    "total exam duration."
                )
            )

            st.caption(
                f"Average time per requested question: "
                f"{exam_duration * 60 / num_questions:.0f} "
                "seconds"
            )

            st.info(
                "The countdown begins only when "
                "you click Start Exam."
            )

        st.warning(
            "Forward-only navigation: once you proceed "
            "to the next question, you cannot return "
            "to previous questions."
        )

    topic = st.text_input(
        "Focus Topic (Optional)",
        placeholder="e.g. Supervised learning",
        max_chars=200,
        disabled=exam_active,
        help=(
            "Leave blank to generate general questions "
            "from the uploaded documents."
        )
    )

    generate_button = st.button(
        "Generate Questions",
        type="primary",
        width="stretch",
        disabled=exam_active
    )

    if exam_active:

        st.caption(
            "Quiz settings are locked "
            "while the exam is running."
        )


    # ==============================================
    # 9. QUESTION GENERATION
    # ==============================================

    if generate_button and not is_exam_active():

        try:

            with st.spinner(
                "Generating personalised questions "
                "from your educational documents..."
            ):

                questions = generate_questions(
                    chunks=st.session_state.chunks,
                    embeddings=st.session_state.embeddings,
                    subject=selected_subject,
                    difficulty=difficulty,
                    num_questions=num_questions,
                    topic=topic
                )

                st.session_state.questions = questions

                st.session_state.quiz_settings = {
                    "subject": selected_subject,
                    "difficulty": difficulty,
                    "requested_questions": num_questions,
                    "mode": quiz_mode,
                    "topic": topic,
                    "timed_exam": timed_exam,
                    "exam_duration": int(exam_duration)
                }

                reset_exam_state()

                st.session_state.quiz_id += 1

            actual_count = len(questions)

            if actual_count < num_questions:

                st.warning(
                    f"{actual_count} valid questions "
                    f"generated out of "
                    f"{num_questions} requested."
                )

            else:

                st.success(
                    f"{actual_count} questions "
                    "generated successfully!"
                )

        except ValueError as error:

            st.error(str(error))

        except Exception:

            st.error(
                "Question generation failed. "
                "Please check your API configuration "
                "or try again."
            )


# ==================================================
# 10. LIVE EXAM TIMER
# ==================================================

@st.fragment(run_every="1s")
def display_exam_timer():
    """Refresh the countdown without regenerating the quiz."""

    if not is_exam_active():
        return

    if check_exam_expiry():

        st.rerun()

    remaining = get_remaining_seconds()

    if remaining is None:

        elapsed = int(
            time.monotonic()
            - st.session_state.exam_start_time
        )

        st.metric(
            "⏱️ Elapsed Time",
            format_time(elapsed)
        )

    else:

        st.metric(
            "⏳ Time Remaining",
            format_time(remaining)
        )

        if remaining <= 60:

            st.warning(
                "Less than or equal to "
                "one minute remaining!"
            )


# ==================================================
# 11. DISPLAY GENERATED QUIZ
# ==================================================

if st.session_state.questions:

    questions = st.session_state.questions

    settings = st.session_state.quiz_settings

    st.divider()

    st.header(
        f"📝 {settings['mode']}"
    )

    st.caption(
        f"Subject: {settings['subject']} | "
        f"Difficulty: {settings['difficulty']} | "
        f"Questions: {len(questions)} | "
        f"PDF Documents: "
        f"{len(st.session_state.documents)}"
    )

    if settings["topic"]:

        st.caption(
            f"Focus topic: {settings['topic']}"
        )

    if len(questions) < settings["requested_questions"]:

        st.warning(
            f"This quiz contains {len(questions)} "
            f"validated questions out of "
            f"{settings['requested_questions']} requested."
        )


    # ==============================================
    # 12. INTERACTIVE STUDY MODE
    # ==============================================

    if settings["mode"] == "Study Mode":

        st.info(
            "Practise at your own pace. Select an answer "
            "and click Check Answer to receive immediate "
            "feedback. You can retry questions at any time."
        )

        # Create quiz-specific session state
        study_key = (
            f"study_results_{st.session_state.quiz_id}"
        )

        if study_key not in st.session_state:

            st.session_state[study_key] = {}

        study_results = st.session_state[study_key]

        # ------------------------------------------
        # Study progress
        # ------------------------------------------

        total_questions = len(questions)

        attempted_count = len(study_results)

        correct_count = sum(
            result["is_correct"]
            for result in study_results.values()
        )

        incorrect_count = (
            attempted_count - correct_count
        )

        unanswered_count = (
            total_questions - attempted_count
        )

        st.subheader("📊 Study Progress")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Attempted",
            f"{attempted_count}/{total_questions}"
        )

        col2.metric(
            "Correct",
            correct_count
        )

        col3.metric(
            "Incorrect",
            incorrect_count
        )

        col4.metric(
            "Unanswered",
            unanswered_count
        )

        st.progress(
            attempted_count / total_questions
        )

        if attempted_count == total_questions:

            percentage = (
                correct_count / total_questions
            ) * 100

            st.success(
                f"Practice completed! "
                f"Current score: "
                f"{correct_count}/{total_questions} "
                f"({percentage:.1f}%). "
                "You can retry any question."
            )

        st.caption(
            "Study scores reflect your latest checked "
            "answer for each question."
        )

        st.divider()

        # ------------------------------------------
        # Answer visibility
        # ------------------------------------------

        show_answers = st.toggle(
            "Show all answers and explanations",
            value=False,
            key=(
                f"show_answers_"
                f"{st.session_state.quiz_id}"
            )
        )

        # ------------------------------------------
        # Display interactive questions
        # ------------------------------------------

        for index, question in enumerate(questions):

            question_key = (
                f"study_{st.session_state.quiz_id}_"
                f"question_{index}"
            )

            correct_index = question["correct_index"]

            correct_answer = question["options"][
                correct_index
            ]

            with st.container(border=True):

                st.markdown(
                    f"**Question {index + 1}. "
                    f"{question['question']}**"
                )

                selected_answer = st.radio(
                    "Select your answer:",
                    options=list(range(4)),
                    index=None,
                    format_func=lambda option_index,
                    options=question["options"]: (
                        f"{chr(65 + option_index)}. "
                        f"{options[option_index]}"
                    ),
                    key=question_key
                )

                # ----------------------------------
                # Check selected answer
                # ----------------------------------

                check_col, retry_col = st.columns(2)

                with check_col:

                    check_button = st.button(
                        "Check Answer",
                        key=f"{question_key}_check",
                        type="primary",
                        width="stretch",
                        disabled=selected_answer is None
                    )

                with retry_col:

                    def reset_study_question(
                        question_index=index,
                        widget_key=question_key,
                        results_key=study_key
                    ):
                        """Reset an individual practice question."""

                        st.session_state[
                            results_key
                        ].pop(question_index, None)

                        st.session_state[
                            widget_key
                        ] = None

                    st.button(
                        "Try Again",
                        key=f"{question_key}_retry",
                        width="stretch",
                        on_click=reset_study_question,
                        disabled=(
                            selected_answer is None
                            and index not in study_results
                        )
                    )

                if check_button:

                    study_results[index] = {
                        "selected_answer": selected_answer,
                        "is_correct": (
                            selected_answer == correct_index
                        )
                    }

                    st.rerun()

                # ----------------------------------
                # Display immediate feedback
                # ----------------------------------

                result = study_results.get(index)

                if result is not None:

                    checked_answer = result[
                        "selected_answer"
                    ]

                    if selected_answer != checked_answer:

                        st.info(
                            "Your selection has changed. "
                            "Click Check Answer to "
                            "check your new answer."
                        )

                    elif result["is_correct"]:

                        st.success(
                            "✅ Correct! Well done."
                        )

                    else:

                        st.error(
                            "❌ Incorrect answer. "
                            "Review the explanation "
                            "and try again."
                        )

                # ----------------------------------
                # Answer and explanation
                # ----------------------------------

                if show_answers or result is not None:
                    st.divider()
                    st.markdown(
                        "### Answer and Explanation"
                    )

                    st.info(
                        f"Correct answer: "
                        f"{chr(65 + correct_index)}. "
                        f"{correct_answer}"
                    )

                    st.markdown(
                        "**Explanation**"
                    )

                    st.write(
                        question["explanation"]
                    )

                    st.markdown(
                        "**Supporting Evidence**"
                    )

                    st.info(
                        question["evidence"]
                    )

                    show_question_source(question)


    # ==============================================
    # 13. EXAM MODE
    # ==============================================

    elif settings["mode"] == "Exam Mode":

        total_questions = len(questions)


        # ------------------------------------------
        # 13.1 Exam instructions before starting
        # ------------------------------------------

        if not st.session_state.exam_started:

            st.subheader("Exam Instructions")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Questions",
                total_questions
            )

            col2.metric(
                "Difficulty",
                settings["difficulty"]
            )

            if settings["timed_exam"]:

                col3.metric(
                    "Exam Duration",
                    f"{settings['exam_duration']} min"
                )

            else:

                col3.metric(
                    "Exam Duration",
                    "Untimed"
                )

            st.markdown(
                """
                - Questions are displayed one at a time.
                - Select an answer before proceeding.
                - Previous questions cannot be revisited.
                - Answers are locked when you proceed.
                - Each correct answer earns one mark.
                - Unanswered questions receive zero marks.
                - Results appear after exam submission.
                """
            )

            if settings["timed_exam"]:

                st.info(
                    "Your countdown will start immediately "
                    "after clicking Start Exam. "
                    "The exam will automatically submit "
                    "when time expires."
                )

            if st.button(
                "Start Exam",
                type="primary",
                width="stretch"
            ):

                start_exam()

                st.rerun()


        # ------------------------------------------
        # 13.2 Active exam
        # ------------------------------------------

        elif not st.session_state.exam_submitted:

            if check_exam_expiry():

                st.rerun()

            current_index = (
                st.session_state.current_question_index
            )

            question = questions[current_index]

            timer_col, progress_col = st.columns(2)

            with timer_col:

                display_exam_timer()

            with progress_col:

                st.metric(
                    "Questions Completed",
                    f"{len(st.session_state.exam_answers)}"
                    f"/{total_questions}"
                )

            st.progress(
                len(st.session_state.exam_answers)
                / total_questions
            )

            st.subheader(
                f"Question {current_index + 1} "
                f"of {total_questions}"
            )

            with st.container(border=True):

                st.markdown(
                    f"**{question['question']}**"
                )

                selected_answer = st.radio(
                    "Select your answer:",
                    options=list(range(4)),
                    index=None,
                    format_func=lambda option_index: (
                        f"{chr(65 + option_index)}. "
                        f"{question['options'][option_index]}"
                    ),
                    key=(
                        f"exam_"
                        f"{st.session_state.quiz_id}_"
                        f"question_{current_index}"
                    )
                )

                is_last_question = (
                    current_index == total_questions - 1
                )

                button_label = (
                    "Submit Exam"
                    if is_last_question
                    else "Next Question"
                )

                next_button = st.button(
                    button_label,
                    type="primary",
                    width="stretch",
                    disabled=selected_answer is None,
                    key=(
                        f"next_"
                        f"{st.session_state.quiz_id}_"
                        f"{current_index}"
                    )
                )

                if next_button:

                    # Reject answers after time expiry
                    if check_exam_expiry():

                        st.rerun()

                    # Save and permanently lock answer
                    st.session_state.exam_answers[
                        current_index
                    ] = selected_answer

                    if is_last_question:

                        submit_exam()

                    else:

                        st.session_state.current_question_index += 1

                    st.rerun()

            st.caption(
                "Once you proceed, your answer is locked. "
                "You cannot return to this question."
            )

            st.caption(
                "Select Next Question or Submit Exam "
                "to record your current answer."
            )


        # ==========================================
        # 14. EXAM RESULTS
        # ==========================================

        else:

            answers = st.session_state.exam_answers

            correct_count = sum(
                answers.get(index)
                == question["correct_index"]
                for index, question in enumerate(questions)
            )

            answered_count = len(answers)

            incorrect_count = (
                answered_count - correct_count
            )

            unanswered_count = (
                total_questions - answered_count
            )

            percentage = (
                correct_count / total_questions
            ) * 100

            elapsed_seconds = int(
                st.session_state.exam_end_time
                - st.session_state.exam_start_time
            )

            st.header("🏆 Exam Results")

            if st.session_state.exam_auto_submitted:

                st.warning(
                    "Time expired. Your exam was "
                    "automatically submitted."
                )

            else:

                st.success(
                    "Exam submitted successfully!"
                )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Final Score",
                f"{correct_count}/{total_questions}"
            )

            col2.metric(
                "Percentage",
                f"{percentage:.1f}%"
            )

            col3.metric(
                "Time Taken",
                format_time(elapsed_seconds)
            )

            col4, col5, col6 = st.columns(3)

            col4.metric(
                "Correct Answers",
                correct_count
            )

            col5.metric(
                "Incorrect Answers",
                incorrect_count
            )

            col6.metric(
                "Unanswered",
                unanswered_count
            )

            st.progress(
                correct_count / total_questions
            )

            st.divider()


            # ======================================
            # 15. DETAILED ANSWER REVIEW
            # ======================================

            st.subheader(
                "📋 Detailed Answer Review"
            )

            for index, question in enumerate(questions):

                user_answer = answers.get(index)

                correct_index = (
                    question["correct_index"]
                )

                correct_answer = question["options"][
                    correct_index
                ]

                is_correct = (
                    user_answer is not None
                    and user_answer == correct_index
                )

                if user_answer is None:

                    status = "⚪ Unanswered"

                elif is_correct:

                    status = "✅ Correct"

                else:

                    status = "❌ Incorrect"

                with st.expander(
                    f"Question {index + 1} — {status}"
                ):

                    st.markdown(
                        f"**{question['question']}**"
                    )

                    for option_index, option in enumerate(
                        question["options"]
                    ):

                        st.write(
                            f"{chr(65 + option_index)}. "
                            f"{option}"
                        )

                    st.divider()

                    # ------------------------------
                    # Display the user's actual answer
                    # ------------------------------

                    st.markdown(
                        "**Your Response**"
                    )

                    if user_answer is None:

                        st.warning(
                            "Your answer: Not answered — "
                            "no answer was recorded."
                        )

                    elif is_correct:

                        st.success(
                            f"Your answer: "
                            f"{chr(65 + user_answer)}. "
                            f"{question['options'][user_answer]}"
                        )

                    else:

                        st.error(
                            f"Your answer: "
                            f"{chr(65 + user_answer)}. "
                            f"{question['options'][user_answer]}"
                        )

                    # Display marks separately
                    marks_awarded = (
                        1 if is_correct else 0
                    )

                    st.write(
                        f"**Marks awarded: "
                        f"{marks_awarded}/1**"
                    )

                    st.divider()

                    # ------------------------------
                    # Display correct answer separately
                    # ------------------------------

                    st.markdown(
                        "**Correct Answer and Explanation**"
                    )

                    st.info(
                        f"Correct answer: "
                        f"{chr(65 + correct_index)}. "
                        f"{correct_answer}"
                    )

                    st.markdown(
                        "**Explanation**"
                    )

                    st.write(
                        question["explanation"]
                    )

                    st.markdown(
                        "**Supporting Evidence**"
                    )

                    st.info(
                        question["evidence"]
                    )

                    # Display original PDF source
                    show_question_source(question)


# ==================================================
# 16. APPLICATION FOOTER
# ==================================================

st.divider()

st.caption(
    "EduQ | AI-Powered Educational Assessment Platform"
)

st.caption(
    "Developed for CS5079 – Applied Artificial Intelligence"
)

st.caption(
    "AI-generated questions may contain inaccuracies. "
    "Verify important information against the "
    "original educational material."
)