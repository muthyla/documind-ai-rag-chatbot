import html

import streamlit as st

from rag_pipeline import (
    extract_text_from_pdf,
    split_into_chunks,
    create_vector_store,
    retrieve_relevant_chunks,
    generate_answer,
)


st.set_page_config(
    page_title="DocuMind AI | Chat with Your Documents",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    '<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">',
    unsafe_allow_html=True,
)
st.markdown(
    '<link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css" rel="stylesheet">',
    unsafe_allow_html=True,
)
st.markdown(
    """
    <style>
    :root {
        --dm-primary: #4F46E5;
        --dm-primary-dark: #4338CA;
        --dm-text: #172033;
        --dm-secondary: #64748B;
        --dm-background: #F8FAFC;
        --dm-card: #FFFFFF;
        --dm-border: #E2E8F0;
        --dm-success: #16A34A;
        --dm-soft-blue: #EEF2FF;
    }

    html, body, [class*="css"] {
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
            "Segoe UI", sans-serif;
    }
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: var(--dm-background);
        color: var(--dm-text);
    }
    [data-testid="stHeader"],
    header[data-testid="stHeader"] {
        background: rgba(248, 250, 252, 0.96);
        border-bottom: 1px solid var(--dm-border);
        color: var(--dm-text);
    }
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"] {
        background: transparent !important;
        color: var(--dm-text) !important;
    }
    [data-testid="stToolbar"] button,
    [data-testid="stHeader"] button {
        color: var(--dm-text) !important;
    }
    [data-testid="stDeployButton"],
    .stDeployButton,
    #MainMenu {
        display: none !important;
    }
    .block-container {
        max-width: 1320px;
        padding: 1.8rem 2rem 3rem;
    }

    [data-testid="stSidebar"] {
        background: var(--dm-card);
        border-right: 1px solid var(--dm-border);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding: 1.3rem 1rem 1.5rem;
    }
    h1, h2, h3, h4, p, label, small {
        color: var(--dm-text);
    }
    .text-primary {
        color: var(--dm-primary) !important;
    }
    .text-success {
        color: var(--dm-success) !important;
    }
    h1 {
        font-weight: 760;
        letter-spacing: -0.045em;
    }
    .dm-brand {
        display: flex;
        align-items: center;
        gap: 0.9rem;
        margin: 0.25rem 0 0;
    }
    .dm-brand-icon {
        display: grid;
        width: 3.2rem;
        height: 3.2rem;
        flex: 0 0 3.2rem;
        place-items: center;
        border-radius: 1rem;
        background: linear-gradient(140deg, #4F46E5, #6366F1);
        box-shadow: 0 0.55rem 1.2rem rgba(79, 70, 229, 0.2);
        color: #fff !important;
        font-size: 1.45rem;
    }
    .dm-brand-icon i {
        color: #FFFFFF !important;
    }
    .dm-brand-name {
        margin: 0;
        color: var(--dm-text);
        font-size: clamp(1.7rem, 3.2vw, 2.25rem);
        font-weight: 760;
        letter-spacing: -0.05em;
        line-height: 1.12;
    }
    .dm-tagline {
        margin: 0.3rem 0 0;
        color: var(--dm-secondary);
        font-size: 0.95rem;
        line-height: 1.5;
    }
    .dm-kicker {
        margin: 1.45rem 0 0.35rem;
        color: var(--dm-primary);
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .dm-title {
        margin: 0;
        color: var(--dm-text);
        font-size: 1.35rem;
        font-weight: 740;
        letter-spacing: -0.035em;
    }
    .dm-description {
        margin: 0.35rem 0 0;
        color: var(--dm-secondary);
        font-size: 0.9rem;
        line-height: 1.6;
    }
    .dm-card {
        margin: 0.8rem 0 0.9rem;
        padding: 1rem;
        border: 1px solid var(--dm-border);
        border-radius: 1rem;
        background: var(--dm-card);
        box-shadow: 0 0.25rem 1rem rgba(15, 23, 42, 0.035);
    }
    .dm-card-heading {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        margin: 0 0 0.55rem;
        color: var(--dm-text);
        font-size: 0.92rem;
        font-weight: 720;
    }
    .dm-card-copy {
        margin: 0;
        color: var(--dm-secondary);
        font-size: 0.84rem;
        line-height: 1.65;
    }
    .dm-status {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        padding: 0.4rem 0.72rem;
        border: 1px solid #CBD5E1;
        border-radius: 999px;
        background: #F1F5F9;
        color: #334155 !important;
        font-size: 0.77rem;
        font-weight: 700;
    }
    .dm-status-ready {
        border-color: #BBF7D0;
        background: #F0FDF4;
        color: #166534 !important;
    }
    .dm-upload-card {
        margin-top: 1rem;
        padding: 1.1rem;
        border: 1px solid var(--dm-border);
        border-radius: 1.1rem;
        background: var(--dm-card);
        box-shadow: 0 0.35rem 1.25rem rgba(15, 23, 42, 0.045);
    }
    .dm-upload-intro {
        margin-top: 1rem;
        padding: 1rem 1.1rem 0.85rem;
        border: 1px solid var(--dm-border);
        border-bottom: 0;
        border-radius: 1rem 1rem 0 0;
        background: var(--dm-card);
    }
    .dm-upload-icon {
        display: grid;
        width: 2.75rem;
        height: 2.75rem;
        flex: 0 0 2.75rem;
        place-items: center;
        border-radius: 0.85rem;
        background: var(--dm-soft-blue);
        color: var(--dm-primary) !important;
        font-size: 1.2rem;
    }
    .dm-upload-title {
        margin: 0;
        color: var(--dm-text);
        font-size: 0.98rem;
        font-weight: 720;
    }
    .dm-upload-subtitle {
        margin: 0.22rem 0 0;
        color: var(--dm-secondary);
        font-size: 0.82rem;
    }
    [data-testid="stFileUploader"] {
        margin-top: -1rem;
        padding: 0.9rem;
        border: 1px solid var(--dm-border);
        border-top: 1px dashed #A5B4FC;
        border-radius: 0 0 1rem 1rem;
        background: #F8FAFF !important;
        color: var(--dm-text) !important;
    }
    [data-testid="stFileUploader"] *,
    [data-testid="stFileUploaderDropzone"] *,
    [data-testid="stFileUploaderDropzone"] {
        color: var(--dm-text) !important;
        background-color: transparent;
    }
    [data-testid="stFileUploaderDropzone"] {
        min-height: 5rem;
        border: 0 !important;
        background: #F8FAFF !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        min-height: 2.3rem;
        padding: 0.4rem 0.9rem;
        border: 1px solid #C7D2FE !important;
        border-radius: 0.65rem !important;
        background: #FFFFFF !important;
        color: var(--dm-primary) !important;
        font-weight: 680;
        box-shadow: none !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        border-color: var(--dm-primary) !important;
        background: #EEF2FF !important;
        color: var(--dm-primary-dark) !important;
    }
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] p {
        color: var(--dm-secondary) !important;
    }
    [data-testid="stFileUploader"] svg {
        fill: var(--dm-primary);
    }
    .dm-file-card {
        display: flex;
        align-items: center;
        gap: 0.8rem;
        margin: 0.85rem 0;
        padding: 0.85rem 0.95rem;
        border: 1px solid var(--dm-border);
        border-radius: 0.85rem;
        background: #FFFFFF;
    }
    .dm-file-icon {
        display: grid;
        width: 2.4rem;
        height: 2.4rem;
        flex: 0 0 2.4rem;
        place-items: center;
        border-radius: 0.7rem;
        background: #FEF2F2;
        color: #DC2626 !important;
        font-size: 1.05rem;
    }
    .dm-file-name {
        overflow-wrap: anywhere;
        margin: 0;
        color: var(--dm-text);
        font-size: 0.88rem;
        font-weight: 690;
    }
    .dm-file-info {
        margin: 0.2rem 0 0;
        color: var(--dm-secondary);
        font-size: 0.77rem;
    }
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        min-height: 2.75rem;
        border: 1px solid var(--dm-primary) !important;
        border-radius: 0.75rem !important;
        background: var(--dm-primary) !important;
        color: #FFFFFF !important;
        font-weight: 700;
        box-shadow: 0 0.35rem 0.85rem rgba(79, 70, 229, 0.17);
        transition: background 120ms ease, transform 120ms ease, box-shadow 120ms ease;
    }
    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        border-color: var(--dm-primary-dark) !important;
        background: var(--dm-primary-dark) !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
        box-shadow: 0 0.55rem 1rem rgba(79, 70, 229, 0.23);
    }
    .stButton > button:focus,
    [data-testid="stFormSubmitButton"] > button:focus {
        box-shadow: 0 0 0 0.2rem rgba(79, 70, 229, 0.22) !important;
    }
    [data-testid="stTextInput"] input {
        min-height: 2.75rem;
        border: 1px solid var(--dm-border);
        border-radius: 0.75rem;
        background: #FFFFFF;
        color: var(--dm-text);
    }
    [data-testid="stTextInput"] input::placeholder {
        color: #64748B;
        opacity: 1;
    }
    [data-testid="stTextInput"] input:focus {
        border-color: var(--dm-primary);
        box-shadow: 0 0 0 0.18rem rgba(79, 70, 229, 0.14);
    }
    [data-testid="stSpinner"] > div {
        border-top-color: var(--dm-primary) !important;
    }
    [data-testid="stAlert"] {
        border-radius: 0.8rem;
    }
    .dm-empty-state {
        margin: 1rem 0;
        padding: 2rem 1.25rem;
        border: 1px solid var(--dm-border);
        border-radius: 1rem;
        background: #FFFFFF;
        text-align: center;
        box-shadow: 0 0.25rem 1rem rgba(15, 23, 42, 0.035);
    }
    .dm-empty-icon {
        display: grid;
        width: 3.2rem;
        height: 3.2rem;
        margin: 0 auto 0.75rem;
        place-items: center;
        border-radius: 1rem;
        background: var(--dm-soft-blue);
        color: var(--dm-primary) !important;
        font-size: 1.4rem;
    }
    .dm-empty-title {
        margin: 0 0 0.35rem;
        color: var(--dm-text);
        font-size: 1rem;
        font-weight: 720;
    }
    .dm-empty-copy {
        max-width: 36rem;
        margin: 0 auto;
        color: var(--dm-secondary);
        font-size: 0.87rem;
        line-height: 1.65;
    }
    .dm-message-row {
        display: flex;
        width: 100%;
        margin: 0.75rem 0;
    }
    .dm-message-user {
        justify-content: flex-end;
    }
    .dm-message-assistant {
        justify-content: flex-start;
    }
    .dm-message-bubble {
        max-width: min(78%, 44rem);
        padding: 0.8rem 1rem;
        border: 1px solid var(--dm-border);
        border-radius: 1rem;
        color: var(--dm-text) !important;
        font-size: 0.9rem;
        line-height: 1.65;
        overflow-wrap: anywhere;
        white-space: pre-wrap;
    }
    .dm-message-bubble.user {
        border-color: #C7D2FE;
        border-bottom-right-radius: 0.3rem;
        background: #EEF2FF;
    }
    .dm-message-bubble.assistant {
        border-bottom-left-radius: 0.3rem;
        background: #FFFFFF;
        box-shadow: 0 0.25rem 0.9rem rgba(15, 23, 42, 0.04);
    }
    .dm-answer-label {
        margin: 0 0 0.45rem;
        color: var(--dm-primary);
        font-size: 0.74rem;
        font-weight: 750;
        letter-spacing: 0.07em;
        text-transform: uppercase;
    }
    .dm-source-label {
        margin: 0.8rem 0 0.4rem;
        color: var(--dm-secondary);
        font-size: 0.73rem;
        font-weight: 730;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .dm-source-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.32rem;
        margin: 0 0.3rem 0.25rem 0;
        padding: 0.33rem 0.6rem;
        border: 1px solid #C7D2FE;
        border-radius: 999px;
        background: #EEF2FF;
        color: #3730A3 !important;
        font-size: 0.74rem;
        font-weight: 680;
    }
    .dm-sidebar-step {
        display: flex;
        align-items: flex-start;
        gap: 0.65rem;
        margin: 0.65rem 0;
        color: var(--dm-secondary);
        font-size: 0.83rem;
        line-height: 1.45;
    }
    .dm-step-number {
        display: grid;
        width: 1.45rem;
        height: 1.45rem;
        flex: 0 0 1.45rem;
        place-items: center;
        border-radius: 50%;
        background: var(--dm-soft-blue);
        color: var(--dm-primary) !important;
        font-size: 0.74rem;
        font-weight: 750;
    }
    .dm-divider {
        height: 1px;
        margin: 1.1rem 0;
        border: 0;
        background: var(--dm-border);
    }
    @media (max-width: 720px) {
        .block-container {
            padding: 1.25rem 1rem 2rem;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding: 1rem 0.85rem 1.2rem;
        }
        .dm-brand {
            align-items: flex-start;
            gap: 0.7rem;
        }
        .dm-brand-icon {
            width: 2.7rem;
            height: 2.7rem;
            flex-basis: 2.7rem;
            border-radius: 0.85rem;
        }
        .dm-tagline {
            font-size: 0.86rem;
        }
        .dm-message-bubble {
            max-width: 92%;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("messages", [])


def render_empty_state(icon, title, copy):
    st.markdown(
        f"""
        <div class="dm-empty-state">
            <div class="dm-empty-icon"><i class="bi {icon}"></i></div>
            <p class="dm-empty-title">{html.escape(title)}</p>
            <p class="dm-empty-copy">{html.escape(copy)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(sources):
    if not sources:
        return

    badges = "".join(
        (
            '<span class="badge rounded-pill dm-source-badge">'
            f'<i class="bi bi-file-earmark-text"></i> Page {html.escape(str(page))}'
            "</span>"
        )
        for page in sources
    )
    st.markdown(
        f'<div class="dm-source-label">Sources in your document</div>{badges}',
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown(
        """
        <div class="dm-brand mb-4">
            <div class="dm-brand-icon"><i class="bi bi-stars"></i></div>
            <div>
                <p class="dm-upload-title" style="font-size:1.12rem;">DocuMind AI</p>
                <p class="dm-file-info">Your document workspace</p>
            </div>
        </div>
        <p class="dm-kicker">Workspace</p>
        <div class="dm-card">
            <p class="dm-card-heading"><i class="bi bi-info-circle text-primary"></i> About this project</p>
            <p class="dm-card-copy">
                Ask natural-language questions about your PDFs. DocuMind finds relevant
                passages and gives grounded answers with page references.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "index" in st.session_state:
        status_text = "Document ready"
        status_class = "dm-status dm-status-ready"
        active_document = st.session_state.get("document_name", "Processed PDF")
        chunk_count = len(st.session_state.get("chunks", []))
        st.markdown(
            f'<span class="{status_class}"><i class="bi bi-check-circle-fill"></i> {status_text}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="dm-card">
                <p class="dm-card-heading"><i class="bi bi-file-earmark-pdf text-danger"></i> Active document</p>
                <p class="dm-card-copy" style="overflow-wrap:anywhere;">{html.escape(active_document)}</p>
                <p class="dm-file-info mt-2"><strong>{chunk_count}</strong> searchable text chunks</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="dm-status"><i class="bi bi-circle"></i> Waiting for a PDF</span>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="dm-card-copy mt-2">Your document status will appear here after processing.</p>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="dm-divider">', unsafe_allow_html=True)
    st.markdown('<p class="dm-card-heading"><i class="bi bi-signpost-2 text-primary"></i> How it works</p>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="dm-sidebar-step"><span class="dm-step-number">1</span><span>Upload a PDF document</span></div>
        <div class="dm-sidebar-step"><span class="dm-step-number">2</span><span>Process its content</span></div>
        <div class="dm-sidebar-step"><span class="dm-step-number">3</span><span>Ask questions and explore</span></div>
        <p class="dm-card-copy mt-3"><i class="bi bi-shield-check text-success"></i> Answers include document page references.</p>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="dm-brand">
        <div class="dm-brand-icon"><i class="bi bi-stars"></i></div>
        <div>
            <h1 class="dm-brand-name">DocuMind AI</h1>
            <p class="dm-tagline">Chat with your documents. Find the answers that matter.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="dm-kicker">Your knowledge workspace</p>', unsafe_allow_html=True)
st.markdown('<p class="dm-title">Start with a document</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="dm-description">Upload a PDF to create a searchable, question-ready workspace.</p>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="dm-upload-intro">
        <div class="row g-3 align-items-center">
            <div class="col-auto">
                <div class="dm-upload-icon"><i class="bi bi-cloud-arrow-up"></i></div>
            </div>
            <div class="col">
                <p class="dm-upload-title">Upload your PDF</p>
                <p class="dm-upload-subtitle">Drag and drop your document or browse your device.</p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
uploaded_file = st.file_uploader(
    "Choose a PDF document",
    type=["pdf"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    file_size_mb = uploaded_file.size / (1024 * 1024)
    size_label = (
        f"{file_size_mb:.2f} MB"
        if file_size_mb >= 1
        else f"{uploaded_file.size / 1024:.0f} KB"
    )
    same_processed_document = (
        "index" in st.session_state
        and st.session_state.get("document_name") == uploaded_file.name
    )
    file_status = "Processed and ready" if same_processed_document else "Ready to process"
    st.markdown(
        f"""
        <div class="dm-file-card">
            <div class="dm-file-icon"><i class="bi bi-file-earmark-pdf-fill"></i></div>
            <div class="flex-grow-1">
                <p class="dm-file-name">{html.escape(uploaded_file.name)}</p>
                <p class="dm-file-info">PDF document &nbsp;·&nbsp; {size_label} &nbsp;·&nbsp; {file_status}</p>
            </div>
            <span class="badge rounded-pill text-bg-light border text-dark">
                <i class="bi bi-check-circle text-success"></i> PDF
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Process document", icon=":material/auto_awesome:", use_container_width=True, type="primary"):
        with st.spinner("Reading your PDF and preparing its knowledge index..."):
            documents = extract_text_from_pdf(uploaded_file)
            chunks = split_into_chunks(documents)

            if not chunks:
                st.error("No readable text was found in this PDF. Please try another document.")
            else:
                index, chunks, embeddings_model = create_vector_store(chunks)
                st.session_state.index = index
                st.session_state.chunks = chunks
                st.session_state.embeddings_model = embeddings_model
                st.session_state.document_name = uploaded_file.name
                st.session_state.messages = []
                st.success("Your document is ready. Ask a question to get started!")
                st.rerun()

st.markdown('<hr class="dm-divider">', unsafe_allow_html=True)
chat_title_col, chat_action_col = st.columns([5, 1], vertical_alignment="bottom")
with chat_title_col:
    st.markdown('<p class="dm-kicker">Ask, explore, understand</p>', unsafe_allow_html=True)
    st.markdown('<p class="dm-title">Chat with your document</p>', unsafe_allow_html=True)
with chat_action_col:
    if st.session_state.messages and st.button("Clear chat", icon=":material/delete_sweep:"):
        st.session_state.messages = []
        st.rerun()

if "index" not in st.session_state:
    render_empty_state(
        "bi-chat-square-text",
        "Your AI workspace is ready",
        "Upload and process a PDF above. Then ask questions in plain language and explore answers with source-page references.",
    )
else:
    if not st.session_state.messages:
        render_empty_state(
            "bi-chat-heart",
            "Your document is ready for questions",
            "Ask about key ideas, summaries, facts, or details. Answers are grounded in the document and include page references when available.",
        )
    else:
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(
                    f"""
                    <div class="dm-message-row dm-message-user">
                        <div class="dm-message-bubble user">{html.escape(message["content"])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                with st.container(border=True):
                    st.markdown('<p class="dm-answer-label"><i class="bi bi-stars"></i> DocuMind AI</p>', unsafe_allow_html=True)
                    st.markdown(message["content"])
                    render_sources(message.get("sources", []))

    with st.form("chat_form", clear_on_submit=True):
        question_col, send_col = st.columns([5, 1], vertical_alignment="bottom")
        with question_col:
            question = st.text_input(
                "Your question",
                placeholder="Ask a question about your PDF...",
                label_visibility="collapsed",
            )
        with send_col:
            submitted = st.form_submit_button(
                "Send",
                icon=":material/send:",
                use_container_width=True,
            )

    if submitted:
        if not question.strip():
            st.warning("Enter a question about your document before sending.")
        else:
            with st.spinner("Searching your document and preparing an answer..."):
                relevant_chunks = retrieve_relevant_chunks(
                    question,
                    st.session_state.index,
                    st.session_state.chunks,
                    st.session_state.embeddings_model,
                )
                result = generate_answer(question, relevant_chunks)

            st.session_state.messages.extend(
                [
                    {"role": "user", "content": question.strip()},
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    },
                ]
            )
            st.rerun()
