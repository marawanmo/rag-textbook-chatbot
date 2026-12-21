\# Textbook Chapter RAG Chatbot



A Retrieval-Augmented Generation (RAG) chatbot that answers questions about a university textbook chapter through a Streamlit chat interface.



\*\*Chapter used:\*\* Chapter 2, \*Words and Tokens\*, from \*Speech and Language Processing\* (Jurafsky \& Martin, draft of August 2026), included as `chapter.pdf`.



\## Features

\- Upload a chapter PDF from the sidebar

\- Chat interface with conversation history

\- Answers shown with supporting references (page numbers and retrieved text)

\- Questions unrelated to the chapter are refused instead of answered without support



\## RAG Pipeline

1\. \*\*Load:\*\* `pypdf` extracts the text of each page and keeps the page number as metadata.

2\. \*\*Chunk:\*\* `RecursiveCharacterTextSplitter` splits the text into chunks of 1000 characters with 200 characters of overlap (138 chunks for this chapter).

3\. \*\*Embed:\*\* Hugging Face `sentence-transformers/all-MiniLM-L6-v2` converts each chunk into a vector.

4\. \*\*Index:\*\* the vectors are stored and indexed in FAISS.

5\. \*\*Retrieve:\*\* the top 4 chunks most similar to the question are fetched (2 more are added using the previous question for follow-ups).

6\. \*\*Generate:\*\* the retrieved chunks are sent to the LLM `openai/gpt-oss-20b` (via the Groq API, temperature 0). The prompt tells the model to answer only from the context and cite pages, and to reply exactly "I couldn't find the answer in this chapter." when the context does not contain the answer.

7\. \*\*Display:\*\* the answer and its supporting chunks are shown in the chat.



\## Project Structure

| File | Purpose |

|---|---|

| `rag.py` | Loading, chunking, embedding and FAISS indexing |

| `app.py` | Streamlit chat interface |

| `evaluate.py` | Runs the 10 test questions and writes `results.csv` |

| `results.csv` | Answers, retrieved pages, scores and notes |

| `chapter.pdf` | The selected textbook chapter |

| `requirements.txt` | Dependencies |



\## How to Run

```bash

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

copy .env.example .env     # then put your Groq API key in .env

streamlit run app.py

```

Then upload `chapter.pdf` from the sidebar and start asking questions.



\## Evaluation

The chatbot was tested with 10 questions from the chapter. Each answer was checked manually against the cited pages and scored from 1 to 5 for accuracy and relevance.



| # | Question | Accuracy | Relevance | Notes |

|---|---|---|---|---|

| 1 | What is tokenization? | 5 | 5 | Matches pages 10 and 1 |

| 2 | What is a morpheme? | 5 | 5 | Matches page 5 |

| 3 | What is the difference between word types and word instances? | 4 | 5 | Correct (14 types, 16 instances) but calls instances "tokens", which the chapter avoids |

| 4 | What is Heaps' law? | 5 | 5 | Matches page 4 |

| 5 | What is a Unicode code point? | 5 | 5 | Matches page 8 |

| 6 | How does UTF-8 encoding work? | 4 | 5 | Matches page 9 but wrongly calls UTF-16 fixed-width |

| 7 | How does the BPE token learner work? | 5 | 5 | Matches page 11 and Fig. 2.6 |

| 8 | What is the role of the BPE encoder? | 5 | 5 | Matches page 13 |

| 9 | What is a regular expression? | 5 | 5 | Matches page 16 |

| 10 | What is minimum edit distance? | 5 | 5 | Matches page 28 |



\*\*Average accuracy: 4.8 / 5. Average relevance: 5.0 / 5.\*\*



\*\*Out-of-scope test:\*\* the question "Who won the 2022 World Cup?" returned "I couldn't find the answer in this chapter." with no references, as intended.



\## Limitations

\- The model sometimes adds small details that are not in the chapter (see questions 3 and 6).

\- Formulas and figures are extracted as plain text, so some content loses its layout.

\- Only one PDF is handled at a time, and follow-up questions use only the last few messages.

