from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def calculate_context_relevance(query: str, docs: list):
    texts = [query] + [doc["text"] for doc in docs]

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(texts)

    scores = cosine_similarity(vectors[0:1], vectors[1:]).flatten()

    return [
        {
            "source": docs[i]["source"],
            "tfidf_relevance": round(float(scores[i]), 4)
        }
        for i in range(len(docs))
    ]


def estimate_hallucination_score(answer: str, docs: list):
    context = " ".join([doc["text"] for doc in docs])

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([answer, context])

    similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

    hallucination_score = 1 - similarity

    return round(float(hallucination_score), 4)


def confidence_score(retrieved_docs: list, hallucination_score: float):
    if not retrieved_docs:
        return 0.0

    avg_similarity = sum(doc["similarity_score"] for doc in retrieved_docs) / len(retrieved_docs)

    confidence = (avg_similarity * 0.6) + ((1 - hallucination_score) * 0.4)

    return round(float(confidence), 4)