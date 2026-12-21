import io
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from rag import build_store

load_dotenv()
REFUSAL = "I couldn't find the answer in this chapter."

@st.cache_resource(show_spinner="Indexing chapter...")
def index(data):
    return build_store(io.BytesIO(data))

st.title("📚 Textbook Chapter Chatbot")
file = st.sidebar.file_uploader("Upload a chapter (PDF)", type="pdf")
if not file:
    st.info("Upload a PDF chapter to start.")
    st.stop()

if st.session_state.get("file") != file.file_id:
    st.session_state.file = file.file_id
    st.session_state.chat = []

store, n = index(file.getvalue())
st.sidebar.success(f"Indexed {n} chunks")

def show(m):
    with st.chat_message(m["role"]):
        st.write(m["text"])
        if m.get("refs"):
            with st.expander("References"):
                for d in m["refs"]:
                    st.markdown(f"**Page {d.metadata['page']}**")
                    st.text(d.page_content)

for m in st.session_state.chat:
    show(m)

if q := st.chat_input("Ask about the chapter"):
    history = st.session_state.chat[-4:]
    last_q = next((m["text"] for m in reversed(history) if m["role"] == "user"), "")
    docs = store.similarity_search(q, k=4)
    if last_q:
        docs += [d for d in store.similarity_search(f"{last_q} {q}", k=2) if d not in docs]
    context = "\n\n".join(f"[Page {d.metadata['page']}] {d.page_content}" for d in docs)
    past = "\n".join(f"{m['role']}: {m['text']}" for m in history)
    prompt = f"""Answer ONLY from the context below. Cite pages like (Page 3).
If the context does not contain the answer, reply exactly: {REFUSAL}
Use the history only to understand follow-up questions.

History:
{past}

Context:
{context}

Question: {q}"""
    user = {"role": "user", "text": q}
    show(user)
    answer = ChatGroq(model="openai/gpt-oss-20b", temperature=0).invoke(prompt).content
    bot = {"role": "assistant", "text": answer, "refs": [] if REFUSAL in answer else docs}
    show(bot)
    st.session_state.chat += [user, bot]