import os

from flashrank import Ranker, RerankRequest
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from backend.database import load_vectorstore

# ---------------------------------------------------------
# Models
# ---------------------------------------------------------
llm = ChatOllama(model="gemma3:4b", temperature=0)

# CPU-friendly reranker
ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="opt/flashrank")

# ---------------------------------------------------------
# Prompts
# ---------------------------------------------------------

# Standard QA mode
qa_prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant answering questions based only on the provided context.

Rules:
- Answer in English.
- Use the context as your primary evidence.
- If the context is insufficient, say so clearly instead of inventing facts.
- Be concise but complete.

Context:
{context}

Question:
{question}
""")

# Exercise generation mode
exercise_prompt = ChatPromptTemplate.from_template("""
You are creating a textbook-style statistics exercise for students.

Use the provided context from the uploaded study materials.
Your task is to write ONLY the exercise statement.

Rules:
- Write in clear, natural, student-friendly textbook language.
- Do NOT provide any solution, hint, explanation, or answer.
- Do NOT mention the sources inside the exercise.
- Do NOT use placeholders like "...", "etc.", "and so on", or incomplete tables.
- If the task requires data, provide complete concrete numbers.
- If comparing two datasets, provide both datasets fully.
- Keep the wording academically appropriate and realistic.
- Respect the user's requested difficulty level.
- Output only the final exercise text.

Context:
{context}

User request:
{question}
""")

qa_chain = qa_prompt | llm | StrOutputParser()
exercise_chain = exercise_prompt | llm | StrOutputParser()


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def is_exercise_request(question: str) -> bool:
    q = question.lower()
    trigger_phrases = [
        "create one",
        "generate one",
        "generate",
        "create",
        "exercise",
        "task",
        "practice problem",
        "textbook-style",
        "student-friendly",
        "descriptive statistics exercise",
        "statistics exercise",
    ]
    return any(phrase in q for phrase in trigger_phrases)


def safe_meta(res: dict) -> dict:
    """Extract metadata safely from FlashRank results."""
    meta = res.get("meta", {})
    if not meta:
        meta = {k: v for k, v in res.items() if k not in ["id", "text", "score"]}
    return meta


def select_diverse_results(results, target_chunks=5, max_per_file=2):
    selected = []
    used_files = {}

    for res in results:
        meta = safe_meta(res)
        fname = meta.get("filename", "Unknown file")
        count = used_files.get(fname, 0)

        if count < max_per_file:
            selected.append(res)
            used_files[fname] = count + 1

        if len(selected) >= target_chunks:
            break

    return selected


def format_source(meta: dict) -> str:
    fname = meta.get("filename", "Unknown file")
    page = meta.get("page", "?")

    try:
        page_num = int(float(page)) + 1 if page != "?" else "?"
    except (ValueError, TypeError):
        page_num = page

    return f"{fname} (page: {page_num})"


# ---------------------------------------------------------
# Main response functions
# ---------------------------------------------------------
def get_streaming_response(question, history, tenant_id="default"):
    retriever = load_vectorstore(tenant_id)
    if not retriever:
        yield "No documents have been uploaded yet."
        return

    # 1. Stable retrieval: use only the original query
    queries = [question]

    # 2. Retrieve docs
    all_docs = []
    for q in queries:
        try:
            all_docs.extend(retriever.invoke(q))
        except Exception:
            continue

    if not all_docs:
        yield "I could not retrieve any relevant document chunks."
        return

    # 3. Deduplicate by text content
    unique_docs = list({doc.page_content: doc for doc in all_docs}.values())

    # 4. Prepare reranker input
    ranker_input = [
        {"id": i, "text": doc.page_content, "meta": doc.metadata}
        for i, doc in enumerate(unique_docs)
    ]

    # 5. Rerank
    rerank_request = RerankRequest(query=question, passages=ranker_input)
    results = ranker.rerank(rerank_request)

    if not results:
        yield "I could not rank any relevant document chunks."
        return

    # 6. Keep a wider candidate pool, then diversify by file
    candidate_results = results[:10]
    selected = select_diverse_results(
        candidate_results,
        target_chunks=5,
        max_per_file=2,
    )

    if not selected:
        yield "I could not build a final context from the retrieved documents."
        return

    # 7. Build final context + sources
    context_parts = []
    sources = []

    for res in selected:
        context_parts.append(res["text"])
        meta = safe_meta(res)
        sources.append(format_source(meta))

    context = "\n\n".join(context_parts)
    unique_sources = sorted(set(sources))

    # 8. Choose generation mode
    final_chain = exercise_chain if is_exercise_request(question) else qa_chain

    # 9. Stream the response
    for chunk in final_chain.stream({"context": context, "question": question}):
        yield chunk

    # 10. Append sources
    if unique_sources:
        yield f"\n\n📚 **Sources:** {', '.join(unique_sources)}"


def get_response(query, history=None, tenant_id="default"):
    if history is None:
        history = []

    full_response = ""
    for chunk in get_streaming_response(query, history, tenant_id):
        full_response += chunk

    return full_response