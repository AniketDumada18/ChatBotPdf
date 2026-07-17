import os
import tempfile
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)
from langchain_chroma import Chroma

# -------------------------
# Load Environment
# -------------------------

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("Google API Key not found.")
    st.stop()

# -------------------------
# Streamlit UI
# -------------------------

st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="wide",
)

st.title("📄 PDF Chatbot using Gemini 2.5 Flash")

DB_PATH = "chroma_db"

# -------------------------
# Upload PDFs
# -------------------------

uploaded_files = st.file_uploader(
    "Upload PDF Files",
    type="pdf",
    accept_multiple_files=True,
)

# -------------------------
# Process PDFs
# -------------------------

if st.button("Process PDFs"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
        st.stop()

    all_docs = []

    with st.spinner("Reading PDFs..."):

        for uploaded_file in uploaded_files:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf",
            ) as tmp_file:

                tmp_file.write(uploaded_file.read())
                pdf_path = tmp_file.name

            loader = PyPDFLoader(pdf_path)

            docs = loader.load()

            all_docs.extend(docs)

            os.remove(pdf_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(all_docs)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
    )

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH,
    )

    st.success("✅ PDFs processed successfully!")

# -------------------------
# Ask Question
# -------------------------

question = st.text_input("Ask a question from your PDF")

if question:

    if not os.path.exists(DB_PATH):
        st.warning("Please process PDFs first.")
        st.stop()

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
    )

    db = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings,
    )

    retriever = db.as_retriever(
        search_kwargs={"k": 4}
    )

    docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
    )

    prompt = f"""
You are an intelligent AI PDF assistant.

Answer ONLY from the context below.

If the answer is not available, reply exactly:

"I couldn't find that information in the uploaded PDF."

Context:
{context}

Question:
{question}
"""

    with st.spinner("Generating Answer..."):

        response = llm.invoke(prompt)

    st.subheader("Answer")

    st.write(response.content)

    with st.expander("Retrieved Chunks"):

        for i, doc in enumerate(docs):

            st.markdown(f"### Chunk {i+1}")

            st.write(doc.page_content)