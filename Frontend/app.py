
import streamlit as st
import requests

st.set_page_config(page_title="Local RAG Chatbot", page_icon="📄", layout="centered")
st.title("📄 Local RAG Chatbot (POC)")

backend_url = "http://localhost:8000"

question = st.text_area("Ask a question based on the local documents:", height=120, placeholder="e.g., Summarize the document")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please type a question.")
    else:
        try:
            with st.spinner("Thinking..."):
                resp = requests.post(f"{backend_url}/ask", json={"question": question}, timeout=120)
                resp.raise_for_status()
                data = resp.json()

            st.subheader("Answer")
            st.write(data.get("answer", ""))

            if "min_distance" in data:
                st.caption(f"Min cosine distance of top hits: {data['min_distance']:.4f} (smaller is more similar)")

            
            st.subheader("Retrieved Context")
            context_used = data.get("context_used", [])
            if context_used:
                combined = "\n\n".join(context_used)
                st.write(combined)
            else:
                st.write("(no context)")


        except Exception as e:
            st.error(f"Request failed: {e}")

st.markdown("---")
st.caption("If you add new files to the /documents folder, reindex the DB.")
if st.button("Reindex Vector DB"):
    try:
        resp = requests.post(f"{backend_url}/reindex", timeout=120)
        st.success(f"Reindex response: {resp.json()}")
    except Exception as e:
        st.error(f"Reindex failed: {e}")
