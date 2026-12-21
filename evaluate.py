import csv, time
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from rag import build_store

load_dotenv()
questions = [
    "What is tokenization?",
    "What is a morpheme?",
    "What is the difference between word types and word instances?",
    "What is Heaps' law?",
    "What is a Unicode code point?",
    "How does UTF-8 encoding work?",
    "How does the BPE token learner work?",
    "What is the role of the BPE encoder?",
    "What is a regular expression?",
    "What is minimum edit distance?",
]
store, _ = build_store("chapter.pdf")
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

with open("results.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["Question", "Answer", "Pages", "Accuracy (1-5)", "Relevance (1-5)"])
    for i, q in enumerate(questions, 1):
        docs = store.similarity_search(q, k=4)
        context = "\n\n".join(f"[Page {d.metadata['page']}] {d.page_content}" for d in docs)
        a = llm.invoke(f"""Answer ONLY from the context below. Cite pages like (Page 3).
If the context does not contain the answer, reply exactly: I couldn't find the answer in this chapter.

Context:
{context}

Question: {q}""").content
        w.writerow([q, a, ", ".join(str(d.metadata["page"]) for d in docs), "", ""])
        print(i, q, "->", a[:100].replace("\n", " "), "\n")
        time.sleep(10)