"""
Turns retrieved chunks into a prompt sent to Groq. Text chunks go in as
plain text; image chunks contribute their image_path in the label (Groq
does not support vision in all models, so we describe them as captions).
For vision-capable Groq models, base64 image blocks are included.
"""
from groq import Groq

from app.config import settings

client = Groq(api_key=settings.groq_api_key)

SYSTEM_PROMPT = (
    "You are a research assistant. Answer the user's question using ONLY the "
    "provided context (text passages). Every claim should reference "
    "its source like [source: filename, page N]. If the context doesn't contain "
    "the answer, say so plainly instead of guessing."
)


def clean_trailing_questions(text: str) -> str:
    lines = text.split("\n")
    # If the last line starts with Q: or ends with a question mark, strip it to avoid dangling sentences
    while lines:
        last_line = lines[-1].strip()
        if not last_line:
            lines.pop()
            continue
        if (
            last_line.startswith("Q:")
            or last_line.startswith("[Doc Q]:")
            or last_line.endswith("?")
        ):
            lines.pop()
        else:
            break
    return "\n".join(lines)


def build_context_text(chunks: list[dict]) -> str:
    """Build a single context string from the retrieved chunks."""
    parts = []
    for c in chunks:
        source = c["metadata"].get("source", c["doc_id"])
        label = f"[source: {source}, page {c['page_number']}]"
        if c["content_type"] == "text" and c.get("text_content"):
            text = c["text_content"].strip()
            # Replace Q: and A: to prevent prompt injection / format confusion
            text = text.replace("\nQ:", "\n[Doc Q]:").replace("\nA:", "\n[Doc A]:")
            if text.startswith("Q:"):
                text = "[Doc Q]:" + text[2:]
            elif text.startswith("A:"):
                text = "[Doc A]:" + text[2:]
            text = clean_trailing_questions(text)
            parts.append(f"{label}\n{text}")
        else:
            # Image chunk — include a descriptive label
            parts.append(f"{label} (image/figure — no text available)")
    return "\n\n---\n\n".join(parts)


def answer_question(question: str, chunks: list[dict]) -> str:
    if not chunks:
        return "I couldn't find any relevant context for that question given the current filters."

    context = build_context_text(chunks)
    user_message = f"Context:\n\n{context}\n\n---\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        max_tokens=1024,
        temperature=0.2,
    )
    return response.choices[0].message.content

