import streamlit as st
from rag import generate_answer

st.set_page_config(
    page_title="Advanced Smart Recruitment RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("Advanced AI-Powered Smart Recruitment RAG Chatbot")

st.write(
    "Ask questions continuously about the uploaded resume and job description. "
    "This Advanced RAG system uses query rewriting, vector retrieval, reranking, "
    "verified skill analysis, and source-based answer generation."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

        if message["role"] == "assistant" and "sources" in message:
            with st.expander("Sources Used"):
                for source in message["sources"]:
                    st.write(f"**File:** {source['filename']}")
                    st.write(f"**Chunk ID:** {source['chunk_id']}")
                    st.write(f"**Similarity Score:** {source['score']}")
                    st.write(f"**Rerank Score:** {source.get('rerank_score', 'N/A')}")
                    st.write(f"**Preview:** {source['preview']}")
                    st.write("---")

question = st.chat_input("Ask your question here...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Advanced RAG is analyzing..."):
            answer, sources = generate_answer(question)

        st.write(answer)

        with st.expander("Sources Used"):
            for source in sources:
                st.write(f"**File:** {source['filename']}")
                st.write(f"**Chunk ID:** {source['chunk_id']}")
                st.write(f"**Similarity Score:** {source['score']}")
                st.write(f"**Rerank Score:** {source.get('rerank_score', 'N/A')}")
                st.write(f"**Preview:** {source['preview']}")
                st.write("---")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
