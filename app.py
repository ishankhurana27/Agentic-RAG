import streamlit as st
from pdf_utils import save_uploaded_file, load_pdf_documents, chunk_documents, index_documents
from agentic_rag import get_answer

# Streamlit UI
st.set_page_config(page_title="DocuMind AI", layout="wide")
st.title("📘 DocuMind AI - Agentic Research Assistant")
st.markdown("### Ask questions about your uploaded PDF documents")

# File Upload
uploaded_pdf = st.file_uploader("Upload a PDF", type="pdf")
if uploaded_pdf:
    saved_path = save_uploaded_file(uploaded_pdf)
    raw_docs = load_pdf_documents(saved_path)
    processed_chunks = chunk_documents(raw_docs)
    index_documents(processed_chunks)
    st.success("✅ Document processed successfully!")

    user_input = st.text_input("Enter your question:")
    if user_input:
        with st.spinner("Analyzing..."):
            answer = get_answer(user_input)
        st.markdown(f"**🤖 DocuMind AI Answer:** {answer}")
