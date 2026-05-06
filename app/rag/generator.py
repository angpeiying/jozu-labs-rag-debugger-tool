from openai import OpenAI
from app.config import OPENAI_API_KEY, LLM_MODEL

client = OpenAI(api_key=OPENAI_API_KEY)


def generate_answer(query: str, retrieved_docs: list):
    context = "\n\n".join([
        f"Source: {doc['source']}\nContent: {doc['text']}"
        for doc in retrieved_docs
    ])

    prompt = f"""
You are a RAG assistant.

Answer the user question using ONLY the provided context.

If the answer is not found in the context, say:
"I don't have enough information from the retrieved documents."

Question:
{query}

Context:
{context}
"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a careful RAG assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=512
    )

    return response.choices[0].message.content