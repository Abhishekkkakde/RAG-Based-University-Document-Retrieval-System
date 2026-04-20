import streamlit as st
import os
from dotenv import load_dotenv
from rag import load_faiss_index, process_query

load_dotenv()

st.set_page_config(page_title="University Assistant", page_icon="🎓", layout="centered")

st.title("🎓 University RAG & Comparison Engine")

# Check for API key in environment
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    st.warning("⚠️ GOOGLE_API_KEY not found in environment.")
    temp_key = st.text_input("Enter your Google Gemini API Key:", type="password")
    if temp_key:
        os.environ["GOOGLE_API_KEY"] = temp_key
        st.success("API Key saved for this session!")
        st.rerun()
    st.stop()

@st.cache_resource
def get_vectorstore():
    return load_faiss_index()

vectorstore = get_vectorstore()

if not vectorstore:
    st.error("Vector database (`faiss_index`) not found! Please run `python indexing.py` to create the index.")
    st.stop()

st.markdown("""
*Powered by **LangChain**, **FAISS**, and **Google Gemini***

Ask me questions about universities like **VIT**, **NIIT**, or **SRM**. 
You can switch on **Comparison Mode** if you want to effectively compare two institutions.
""")

compare_mode = st.toggle("🔍 Enable Comparison Mode Flow", value=False, help="Retrieves more context to ensure both universities are properly found in the data.")

query = st.text_input("Ask a question:", placeholder="Example: Compare the fees and placements of NIIT vs VIT")

if st.button("Search", type="primary"):
    if query:
        with st.spinner("Searching context and generating answer..."):
            answer, related_questions = process_query(query, vectorstore, compare_mode=compare_mode)
            
            st.divider()
            st.subheader("Answer")
            st.markdown(answer)
            
            if related_questions:
                st.subheader("💡 Related Questions")
                for rq in related_questions:
                    st.markdown(f"- {rq}")
    else:
        st.warning("Please enter a query.")
