
import re

from openai import OpenAI, APIError, RateLimitError, AuthenticationError
from app.core.config import OPENAI_API_KEY, OPENAI_MODEL


client = OpenAI(api_key=OPENAI_API_KEY)


# Generate a normal AI response
def generate_answer(question: str) -> str:

    try:
        response = client.responses.create(
            model=OPENAI_MODEL,
            input=question,
            max_output_tokens=500
        )

        return response.output_text.strip()

    except AuthenticationError:
        raise RuntimeError("OpenAI authentication failed.")

    except RateLimitError:
        raise RuntimeError("OpenAI API rate limit or quota exceeded.")

    except APIError:
        raise RuntimeError("OpenAI service is temporarily unavailable.")


# Generate embeddings for document chunks
def generate_embeddings(chunks: list[str]) -> list[list[float]]:

    try:
        if not chunks:
            return []

        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=chunks
        )

        return [item.embedding for item in response.data]

    except AuthenticationError:
        raise RuntimeError("OpenAI authentication failed.")

    except RateLimitError:
        raise RuntimeError("OpenAI API rate limit or quota exceeded.")

    except APIError:
        raise RuntimeError("OpenAI embedding service is unavailable.")


# Generate embedding for a user question
def generate_query_embedding(question: str) -> list[float]:

    embeddings = generate_embeddings([question])

    return embeddings[0]


# Rewrite follow-up questions using conversation history
def rewrite_followup_question(
    question: str,
    conversation_history: list[dict] | None = None
) -> str:

    if not conversation_history:
        return question

    history_text = "\n".join(
        f"{message['role'].capitalize()}: {message['content']}"
        for message in conversation_history
    )

    prompt = f"""
You are a search query rewriting assistant.

Rewrite the latest user question into a standalone
question suitable for searching uploaded documents.

Rules:
- Preserve the user's original intent.
- Resolve references using conversation history.
- Include only the context needed to understand the question.
- Do not answer the question.
- Do not invent facts.
- Return only the rewritten question.

Conversation History:
{history_text}

Latest User Question:
{question}

Standalone Search Question:
"""

    rewritten_question = generate_answer(prompt)

    return rewritten_question if rewritten_question else question


# Generate a source-grounded RAG answer with precise citations
def generate_rag_answer(
    question: str,
    context: str,
    conversation_history: list[dict] | None = None
) -> str:

    history_text = ""

    if conversation_history:
        history_text = "\n".join(
            f"{message['role'].capitalize()}: {message['content']}"
            for message in conversation_history
        )

    prompt = f"""
You are an AI Knowledge Assistant.

Answer the user's question using ONLY the retrieved document context.

STRICT SOURCE-GROUNDING RULES:

1. Use only information contained in the document context.
2. Never invent facts, names, skills, dates or figures.
3. Do not use general knowledge to fill missing information.
4. If information is unavailable, clearly say so.
5. If only part of the question can be answered,
   answer the supported part and mention what is missing.
6. Use conversation history only to understand follow-up questions.
7. Never treat previous AI responses as verified document facts.
8. Every factual sentence must have an inline citation.
9. Use only citation IDs explicitly provided in the document context.
10. Never invent or modify citation IDs.
11. Match each claim to the specific page that supports it.
12. Do not cite a page merely because it belongs to the same document.
13. If a claim is supported by multiple pages, cite each relevant page.
14. Keep unrelated facts in separate sentences with their own citations.
15. If the retrieved context does not support a claim, do not make it.

ANSWER QUALITY AND FORMATTING RULES:

1. Avoid repeating the same skill, technology or fact.
2. Combine related information into meaningful categories.
3. Use concise bullet points when listing skills or information.
4. Keep distinct categories separate, such as:
   - Frontend
   - Backend and APIs
   - Databases
   - Tools and DevOps
   - Projects and technologies
5. Do not create a category if the document does not support it.
6. Do not repeat a skill in multiple categories unless the context
   clearly describes different uses of that skill.
7. Preserve specific technology names and terminology from the source.
8. Do not add explanations or definitions that are absent from the source.
9. Keep project-specific technologies separate from general skills
   when the source makes that distinction.
10. Prefer a concise answer over repeating similar information.

IMPORTANT CITATION INSTRUCTIONS:

Each context section begins with a citation ID and source information.

For example:

[C1] Source: Resume.pdf, Page: 1
The candidate has experience with React.js and Node.js.

[C2] Source: Resume.pdf, Page: 2
The candidate built a dashboard project.

Correct answer:

**Frontend:** React.js and JavaScript [C1].

**Project technologies:** Dashboard project [C2].

Incorrect answer:

The candidate has experience with React.js, Node.js and built
a dashboard project [C1].

The incorrect example attributes information from page 2
to a citation referencing page 1.

CONVERSATION HISTORY:
{history_text}

RETRIEVED DOCUMENT CONTEXT:
{context}

CURRENT USER QUESTION:
{question}

Provide a clear, concise and structured answer with precise inline citations.
"""

    return generate_answer(prompt)


# Validate whether an answer is supported by retrieved context
def validate_answer_grounding(
    question: str,
    context: str,
    answer: str
) -> dict:

    prompt = f"""
You are a strict document-grounding evaluator.

Evaluate whether the proposed answer is fully supported
by the retrieved document context.

Rules:

- Treat the document context as the only source of truth.
- Do not use outside knowledge.
- Check factual claims, names, numbers, dates and examples.
- Check whether each factual statement is supported by its cited page.
- Check whether citation IDs refer to the correct supporting page.
- Mark unsupported claims as unsupported.
- Mark incorrect citation attribution as unsupported.
- Do not rewrite or improve the answer.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

PROPOSED ANSWER:
{answer}

Return your evaluation in this exact format:

SUPPORTED: YES or NO
REASON: A short explanation.
"""

    evaluation = generate_answer(prompt)

    supported = (
        evaluation.strip()
        .upper()
        .startswith("SUPPORTED: YES")
    )

    return {
        "is_supported": supported,
        "evaluation": evaluation
    }


# Validate inline citation references deterministically
def validate_inline_citations(
    answer: str,
    context: str
) -> dict:

    available_ids = set(
        re.findall(r"\[(C\d+)\]", context)
    )

    used_ids = set(
        re.findall(r"\[(C\d+)\]", answer)
    )

    unknown_ids = sorted(used_ids - available_ids)

    factual_lines = []

    for line in answer.splitlines():

        line = line.strip()

        if not line:
            continue

        if line.startswith("#"):
            continue

        if line.endswith(":"):
            continue

        if (
            "not found in the uploaded documents" in line.lower()
            or "not available in the retrieved" in line.lower()
        ):
            continue

        cleaned_line = re.sub(
            r"^\s*[-*•]\s*",
            "",
            line
        )

        if cleaned_line:
            factual_lines.append(cleaned_line)

    uncited_lines = [
        line
        for line in factual_lines
        if not re.search(r"\[C\d+\]", line)
    ]

    is_valid = (
        len(available_ids) > 0
        and len(unknown_ids) == 0
        and len(uncited_lines) == 0
    )

    return {
        "is_valid": is_valid,
        "available_citation_ids": sorted(available_ids),
        "used_citation_ids": sorted(used_ids),
        "unknown_citation_ids": unknown_ids,
        "uncited_lines": uncited_lines
    }
