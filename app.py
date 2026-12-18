
import streamlit as st
from pypdf import PdfReader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="SummarizeAI | Text Summarizer",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- MODELS ----------------

MODELS = {
    "DistilBART (Faster)": "sshleifer/distilbart-cnn-12-6",
    "BART Large (Quality)": "facebook/bart-large-cnn",
}

LENGTHS = {
    "Short": (30, 80),
    "Medium": (60, 150),
    "Long": (100, 250),
}

CHUNK_WORDS = 600


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

* {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #1e1b4b,
        #312e81
    );
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* HERO SECTION */

.hero {
    text-align: center;
    padding: 40px 20px;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.13);
    border-radius: 25px;
    margin-bottom: 30px;
    backdrop-filter: blur(15px);
}

.hero-icon {
    font-size: 60px;
}

.hero h1 {
    font-size: 43px;
    font-weight: 800;
    color: white;
    margin: 5px 0;
}

.hero h1 span {
    color: #a78bfa;
}

.hero p {
    color: #cbd5e1;
    font-size: 15px;
}

.feature-row {
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 12px;
    margin-top: 20px;
}

.feature {
    background: rgba(167,139,250,0.15);
    color: #ddd6fe;
    padding: 8px 16px;
    border-radius: 25px;
    border: 1px solid rgba(167,139,250,0.25);
    font-size: 12px;
}

/* HEADINGS */

h1, h2, h3 {
    color: white !important;
}

.section-title {
    color: #ddd6fe;
    font-size: 23px;
    font-weight: 700;
    margin: 25px 0 15px;
}

.stMarkdown p {
    color: #e2e8f0;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #111827,
        #1e1b4b
    );
}

section[data-testid="stSidebar"] * {
    color: white;
}

/* INPUT FIELDS */

.stTextArea textarea {
    background: #111827 !important;
    color: white !important;
    border: 1px solid #6366f1 !important;
    border-radius: 12px !important;
    font-size: 14px !important;
}

.stTextArea textarea:focus {
    border: 2px solid #a78bfa !important;
    box-shadow: 0 0 8px #6366f1 !important;
}

/* SELECT BOX */

.stSelectbox div[data-baseweb="select"] > div {
    background: #111827;
    color: white;
    border: 1px solid #6366f1;
    border-radius: 10px;
}

/* RADIO BUTTONS */

.stRadio label {
    color: white !important;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.05);
    border: 2px dashed #818cf8;
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stFileUploader"] * {
    color: white;
}

/* BUTTONS */

.stButton button {
    width: 100%;
    height: 48px;
    background: linear-gradient(
        90deg,
        #7c3aed,
        #4f46e5
    );
    color: white;
    border: none;
    border-radius: 12px;
    font-size: 15px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton button:hover {
    background: linear-gradient(
        90deg,
        #6d28d9,
        #4338ca
    );
    color: white;
    transform: translateY(-2px);
    border: none;
}

/* DOWNLOAD BUTTON */

.stDownloadButton button {
    width: 100%;
    height: 45px;
    background: linear-gradient(
        90deg,
        #059669,
        #10b981
    );
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
}

.stDownloadButton button:hover {
    background: #047857;
    color: white;
    border: none;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: rgba(255,255,255,0.06);
    padding: 10px;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    color: #ddd6fe;
    border-radius: 8px;
}

.stTabs [aria-selected="true"] {
    background: #6d28d9;
    color: white;
}

/* CONTAINERS */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.13);
    border-radius: 18px;
    padding: 18px;
}

/* SUMMARY RESULT CARD */

.result-card {
    background: rgba(124,58,237,0.15);
    border: 1px solid rgba(167,139,250,0.3);
    border-radius: 16px;
    padding: 20px;
    margin: 12px 0;
}

.result-label {
    color: #c4b5fd;
    font-size: 13px;
}

.result-value {
    color: white;
    font-size: 25px;
    font-weight: 700;
}

/* METRICS */

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.06);
    padding: 15px;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.12);
}

[data-testid="stMetricLabel"] {
    color: #c4b5fd;
}

[data-testid="stMetricValue"] {
    color: white;
}

/* PROGRESS */

.stProgress > div > div > div {
    background: linear-gradient(
        90deg,
        #8b5cf6,
        #6366f1
    );
}

/* ALERTS */

.stAlert {
    border-radius: 12px;
}

/* EXPANDER */

[data-testid="stExpander"] {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 12px;
}

/* FOOTER */

.footer {
    text-align: center;
    padding: 30px 0 5px;
    color: #94a3b8;
    font-size: 12px;
}

hr {
    border-color: rgba(255,255,255,0.15);
}

/* MOBILE RESPONSIVE */

@media(max-width: 600px) {

    .hero h1 {
        font-size: 32px;
    }

    .hero-icon {
        font-size: 45px;
    }

    .block-container {
        padding: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource(
    show_spinner="Loading AI model... First run downloads the model."
)
def load_model(model_id):

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id
    )

    model.eval()

    return tokenizer, model


# ---------------- CHUNK TEXT ----------------

def chunk_text(text, size=CHUNK_WORDS):

    words = text.split()

    return [
        " ".join(words[i:i + size])
        for i in range(0, len(words), size)
    ]


# ---------------- SUMMARIZE CHUNK ----------------

def summarize_chunk(
    text,
    tokenizer,
    model,
    min_len,
    max_len
):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    with torch.inference_mode():

        ids = model.generate(
            **inputs,
            min_length=min_len,
            max_length=max_len,
            num_beams=4,
            length_penalty=2.0,
            no_repeat_ngram_size=3,
            early_stopping=True
        )

    return tokenizer.decode(
        ids[0],
        skip_special_tokens=True
    )


# ---------------- SUMMARIZE FULL TEXT ----------------

def summarize(
    text,
    tokenizer,
    model,
    min_len,
    max_len
):

    chunks = chunk_text(text)

    progress = st.progress(
        0,
        text="Preparing document..."
    )

    parts = []

    for i, chunk in enumerate(chunks, 1):

        words = len(chunk.split())

        chunk_min = min(
            min_len,
            max(1, words // 2)
        )

        result = summarize_chunk(
            chunk,
            tokenizer,
            model,
            chunk_min,
            max_len
        )

        parts.append(result)

        progress.progress(
            i / len(chunks),
            text=f"Summarizing section {i}/{len(chunks)}"
        )

    progress.empty()

    combined = " ".join(parts)

    # Second-stage summarization for long documents
    if len(chunks) > 1:

        combined_words = len(combined.split())

        if combined_words > CHUNK_WORDS:

            combined = summarize_chunk(
                combined,
                tokenizer,
                model,
                min_len,
                max_len
            )

    return combined


# ---------------- READ PDF ----------------

def read_pdf(file):

    reader = PdfReader(file)

    pages = []

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            pages.append(page_text)

    return "\n".join(pages)


# ---------------- SESSION STATE ----------------

if "summary" not in st.session_state:
    st.session_state.summary = None

if "original_text" not in st.session_state:
    st.session_state.original_text = None


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## ⚙️ Settings")

    st.markdown("---")

    model_name = st.selectbox(
        "🤖 Select AI Model",
        list(MODELS.keys())
    )

    length = st.radio(
        "📏 Summary Length",
        list(LENGTHS.keys()),
        index=1
    )

    st.markdown("---")

    st.markdown("### 🧠 About Models")

    st.info("""
    **DistilBART**

    Faster and lighter summarization.

    **BART Large**

    Higher-quality summarization with greater resource requirements.
    """)

    st.markdown("---")

    st.markdown("### ✨ Features")

    st.write("📄 Text summarization")
    st.write("📕 PDF document support")
    st.write("📁 TXT file support")
    st.write("⚡ Long text processing")
    st.write("⬇️ Download summary")

    st.markdown("---")

    st.caption("Powered by Hugging Face Transformers")
    st.caption("No API key required")


# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero">

    <div class="hero-icon">📝</div>

    <h1>Summarize<span>AI</span></h1>

    <p>
        Transform long documents into short, meaningful summaries
        using Artificial Intelligence.
    </p>

    <div class="feature-row">

        <span class="feature">🧠 AI Powered</span>

        <span class="feature">📄 PDF Support</span>

        <span class="feature">⚡ Fast Summarization</span>

        <span class="feature">⬇️ Download TXT</span>

    </div>

</div>
""", unsafe_allow_html=True)


# ---------------- INPUT SECTION ----------------

st.markdown(
    '<div class="section-title">📂 Choose Your Input</div>',
    unsafe_allow_html=True
)

source = st.radio(
    "Select input type",
    ["Paste Text", "Upload File"],
    horizontal=True
)

text = ""

if source == "Paste Text":

    with st.container(border=True):

        text = st.text_area(
            "✍️ Enter your text below",
            height=300,
            placeholder=(
                "Paste an article, notes, research paper, "
                "or report here..."
            ),
            key="input_text"
        )

else:

    with st.container(border=True):

        file = st.file_uploader(
            "📤 Upload your document",
            type=["txt", "pdf"]
        )

        if file:

            try:

                if file.name.lower().endswith(".pdf"):

                    text = read_pdf(file)

                else:

                    text = file.read().decode(
                        "utf-8",
                        errors="ignore"
                    )

                if text.strip():

                    with st.expander("👁️ Preview extracted text"):

                        st.write(
                            text[:3000] +
                            ("..." if len(text) > 3000 else "")
                        )

                else:

                    st.warning(
                        "No readable text found. "
                        "The PDF may contain scanned images."
                    )

            except Exception as e:

                st.error(f"Unable to read file: {e}")


# ---------------- TEXT STATISTICS ----------------

word_count = len(text.split())

col1, col2, col3 = st.columns(3)

col1.metric("📝 Word Count", word_count)

col2.metric("🔠 Characters", len(text))

col3.metric(
    "📚 Estimated Pages",
    max(1, (word_count + 299) // 300) if word_count else 0
)


# ---------------- GENERATE SUMMARY ----------------

st.markdown("")

if st.button(
    "⚡ Generate Summary",
    type="primary",
    use_container_width=True
):

    if word_count < 50:

        st.warning(
            "⚠️ Please provide at least 50 words of text."
        )

    else:

        try:

            tokenizer, model = load_model(
                MODELS[model_name]
            )

            min_len, max_len = LENGTHS[length]

            with st.spinner(
                "🤖 AI is summarizing your document..."
            ):

                summary = summarize(
                    text,
                    tokenizer,
                    model,
                    min_len,
                    max_len
                )

            st.session_state.summary = summary
            st.session_state.original_text = text

            st.success(
                "✅ Summary generated successfully!"
            )

        except Exception as e:

            st.error(
                f"❌ An error occurred: {str(e)}"
            )


# ---------------- RESULTS SECTION ----------------

if (
    st.session_state.summary
    and st.session_state.original_text
):

    original = st.session_state.original_text
    summary = st.session_state.summary

    original_words = len(original.split())
    summary_words = len(summary.split())

    reduction = max(
        0,
        round(
            (1 - summary_words / original_words) * 100
        )
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">📊 Summary Results</div>',
        unsafe_allow_html=True
    )

    # Statistics

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "📄 Original Words",
        original_words
    )

    col2.metric(
        "✨ Summary Words",
        summary_words
    )

    col3.metric(
        "📉 Text Reduction",
        f"{reduction}%"
    )

    st.markdown("")

    # Original and summary side by side

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### 📄 Original Text")

            st.caption(
                f"Total words: {original_words}"
            )

            st.text_area(
                "Original Content",
                value=original[:10000] + (
                    "..." if len(original) > 10000 else ""
                ),
                height=350,
                disabled=True,
                key="original_output"
            )

    with col2:

        with st.container(border=True):

            st.markdown("### ✨ Generated Summary")

            st.caption(
                f"Summary words: {summary_words}"
            )

            st.text_area(
                "AI Summary",
                value=summary,
                height=350,
                disabled=True,
                key="summary_output"
            )

            st.download_button(
                "⬇️ Download Summary",
                data=summary,
                file_name="summary.txt",
                mime="text/plain",
                use_container_width=True
            )

    # Additional information

    with st.expander("📊 Summary Information"):

        st.write(f"**Selected model:** {model_name}")

        st.write(f"**Summary length:** {length}")

        st.write(f"**Original words:** {original_words}")

        st.write(f"**Summary words:** {summary_words}")

        st.write(f"**Word reduction:** {reduction}%")


# ---------------- FOOTER ----------------

st.markdown("""
<hr>

<div class="footer">

    <p>📝 SummarizeAI - Text Summarization System</p>

    <p>
        Built with ❤️ using Python, Streamlit,
        PyTorch & Hugging Face Transformers
    </p>

    <p>© 2026 SummarizeAI | All Rights Reserved</p>

</div>
""", unsafe_allow_html=True)
