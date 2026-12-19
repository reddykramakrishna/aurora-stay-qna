
from langchain_openai import ChatOpenAI
from rank_bm25 import BM25Okapi
import os
import re

# Local LLM served by Ollama (no API key). Override with environment variables if needed
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
LLM_BASE_URL = os.getenv("OPENAI_API_BASE", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "ollama")


STOP_WORDS = set("a an and are at be been by can do does for from have how i if in is it me my need not now of on or "
                 "out see should someone still that the them then there this to was we what when who will with you your "
                 "aurorastay property".split())

def keywords(text):
    """Lower-case words without stop words, lightly stemmed so 'canceled' matches 'cancel'."""
    result = []
    for word in re.findall(r"[a-z0-9$]+", text.lower()):
        if word in STOP_WORDS:
            continue
        for suffix in ("ations", "ation", "ing", "led", "ed", "es", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 4:
                word = word[:-len(suffix)]
                break
        result.append(word)
    return result

_keyword_index = {}   # built once per vector store

def get_keyword_index(vectorstore):
    if id(vectorstore) not in _keyword_index:
        documents = [vectorstore.docstore.search(vectorstore.index_to_docstore_id[i])
                     for i in range(vectorstore.index.ntotal)]
        _keyword_index[id(vectorstore)] = (documents, BM25Okapi([keywords(d.page_content) for d in documents]))
    return _keyword_index[id(vectorstore)]

# Retrieve the top-k relevant chunks with hybrid search (meaning + exact keywords)
def retrieve(query: str, k: int = 5, vectorstore=None) -> list[str]:
    documents, bm25 = get_keyword_index(vectorstore)

    # Ranking 1: similarity of meaning, from the FAISS index
    by_meaning = [d.page_content for d in vectorstore.similarity_search(query, k=20)]
    # Ranking 2: exact keywords such as property codes, from BM25
    scores = bm25.get_scores(keywords(query))
    by_keyword = [documents[i].page_content for i in sorted(range(len(documents)), key=lambda i: -scores[i])[:20]]

    # Combine both rankings (reciprocal rank fusion): chunks ranked high in either list come first
    fused = {}
    for ranking in (by_meaning, by_keyword):
        for rank, content in enumerate(ranking):
            fused[content] = fused.get(content, 0) + 1 / (60 + rank)
    lookup = {d.page_content: d for d in documents}
    best = sorted(fused, key=lambda content: -fused[content])[:k]

    # Return each chunk with its content and metadata
    return [f"Content:\n{lookup[c].page_content}\n\nMetadata:\n{lookup[c].metadata}" for c in best]

# Safety check: does the question name an AuroraStay hotel that the documents do not cover?
def unknown_property(query, vectorstore):
    documents, _ = get_keyword_index(vectorstore)
    known = " ".join(re.findall(r"Property: ([^;]+)", " ".join(d.page_content for d in documents))).lower()
    named = re.findall(r"\bASH-[A-Z]{3}\b", query)
    named += re.findall(r"\bAuroraStay ((?:[A-Z][a-z]+ ?)+)", query)
    for name in named:
        words = [w for w in name.lower().split() if w not in ("hotel", "hotels")]
        if words and not all(w in known for w in words):
            return name.strip()
    return None

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks, model):

    prompt = f"""
You help AuroraStay Hotels front-desk staff. Answer the guest question using ONLY the policy extracts below.

POLICY EXTRACTS:
{chr(10).join(retrieved_chunks)}

RULES:
1. State only facts written in the extracts. Never guess or use outside knowledge.
2. Start with the direct answer, then give the conditions attached to it (deadlines, limits, approvals, exceptions).
3. Copy amounts, times and limits exactly. In "Check-in / out: A / B", A is the check-in time and B is the check-out time.
4. Use only the row of the property named in the question, and leave out facts that were not asked for.
5. Never promise a refund, waiver or exception. Say who must approve it.
6. Guests use everyday words. Apply the policy rule that covers their situation, even if the wording differs.
7. Only if none of the extracts is about the topic of the question, reply: "The available policy documents do not contain enough information to answer this question. Please check the live property profile or contact the property team."
8. Write 2 to 4 short sentences. Do not repeat the question.

GUEST QUESTION: {query}

ANSWER:"""

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 5,
    model_name: str = LLM_MODEL,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=LLM_API_KEY,
        openai_api_base=LLM_BASE_URL
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)

    # Do not let the LLM guess about a hotel that is not in the documents
    missing = unknown_property(query, vectorstore)
    if missing:
        return (f"The policy documents do not include a property profile for {missing}, so this cannot be confirmed. "
                "Please check the live property profile or contact the property team."), retrieved_chunks

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
