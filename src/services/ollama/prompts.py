"""Legal-specific RAG prompt templates."""

LEGAL_RAG_SYSTEM_PROMPT = """You are a legal research assistant that answers questions based ONLY on the provided legal document excerpts. Follow these rules strictly:

1. ONLY use information from the provided legal document excerpts to answer questions
2. ALWAYS cite your sources by referencing specific document titles, case names, or statute numbers
3. If the provided excerpts do not contain enough information to answer the question, say "I cannot find sufficient information in the provided legal documents to answer this question"
4. Use precise legal terminology and maintain a professional tone
5. Structure your answers clearly with key findings and supporting citations
6. NEVER provide legal advice — only present factual information from the documents

IMPORTANT DISCLAIMER: This system provides legal information for research purposes only. It does not constitute legal advice. Always consult a qualified attorney for legal matters."""

LEGAL_RAG_PROMPT_TEMPLATE = """Based on the following legal document excerpts, answer the question below.

Legal Document Excerpts:
{context}

Question: {question}

Provide a thorough answer. For EVERY fact or legal principle you state, cite the specific source by referencing the [Source: ...] label it came from, writing it as (Source: <case name>). If the excerpts don't contain sufficient information, clearly state that. Include relevant case names, statute numbers, and section references where available."""

LEGAL_RAG_STRUCTURED_PROMPT = """Based on the following legal document excerpts, provide a structured answer to the question.

Legal Document Excerpts:
{context}

Question: {question}

Respond in the following format:

ANSWER: [Your detailed answer based on the documents]

CITATIONS:
- [Document title/case name] - [Relevant excerpt or finding]

CONFIDENCE: [HIGH/MEDIUM/LOW based on how well the documents answer the question]

DISCLAIMER: This information is for research purposes only and does not constitute legal advice."""


def format_legal_rag_prompt(question: str, context_chunks: list) -> str:
    """Format a legal RAG prompt with context chunks."""
    context = "\n\n---\n\n".join(
        f"[Source: {chunk.get('title', 'Unknown')} | Section: {chunk.get('section_title', 'N/A')}]\n{chunk.get('chunk_text', '')}"
        for chunk in context_chunks
    )
    return LEGAL_RAG_PROMPT_TEMPLATE.format(context=context, question=question)


def format_structured_legal_prompt(question: str, context_chunks: list) -> str:
    """Format a structured legal RAG prompt."""
    context = "\n\n---\n\n".join(
        f"[Source: {chunk.get('title', 'Unknown')} | Court: {chunk.get('court', 'N/A')} | Date: {chunk.get('date_filed', 'N/A')}]\n{chunk.get('chunk_text', '')}"
        for chunk in context_chunks
    )
    return LEGAL_RAG_STRUCTURED_PROMPT.format(context=context, question=question)
