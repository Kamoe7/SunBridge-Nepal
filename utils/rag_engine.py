import re
import math
import numpy as np
from typing import List


def chunk_by_section(text: str, max_chunk_size: int = 600) -> List[str]:
    chunks = []
    current_chunk = []
    current_size = 0

    for line in text.split("\n"):
        line_size = len(line)
        is_heading = bool(re.match(r'^(SECTION\s+\d|[2-7]\.\d)', line.strip()))

        if is_heading and current_chunk:
            chunks.append("\n".join(current_chunk).strip())
            current_chunk = [line]
            current_size = line_size
        elif current_size + line_size > max_chunk_size and current_chunk:
            chunks.append("\n".join(current_chunk).strip())
            current_chunk = [line]
            current_size = line_size
        else:
            current_chunk.append(line)
            current_size += line_size

    if current_chunk:
        chunks.append("\n".join(current_chunk).strip())

    return [c for c in chunks if len(c.strip()) > 50]


def tokenize(text: str) -> List[str]:
    return re.findall(r'\b[a-zA-Z0-9]+\b', text.lower())


class TFIDFRetriever:
    def __init__(self, documents: List[str]):
        self.documents = documents
        self.vocab = {}
        self.idf = {}
        self.doc_vectors = []
        self._build_index()

    def _build_index(self):
        # build vocabulary and doc term freq
        doc_tfs = []
        for doc in self.documents:
            tokens = tokenize(doc)
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            # Normalize
            total = sum(tf.values()) or 1
            tf = {k: v / total for k, v in tf.items()}
            doc_tfs.append(tf)
            for t in tf:
                self.vocab[t] = self.vocab.get(t, 0) + 1

        # IDF
        N = len(self.documents)
        self.idf = {t: math.log(N / (1 + df)) for t, df in self.vocab.items()}
        self.vocab_list = list(self.vocab.keys())
        self.vocab_idx = {t: i for i, t in enumerate(self.vocab_list)}

        # TF-IDF vectors
        for tf in doc_tfs:
            vec = np.zeros(len(self.vocab_list))
            for t, w in tf.items():
                if t in self.vocab_idx:
                    vec[self.vocab_idx[t]] = w * self.idf.get(t, 0)
            self.doc_vectors.append(vec)

        self.doc_matrix = np.array(self.doc_vectors)
        print(
            f"[RAG] Indexed {len(self.documents)} NEPQA chunks (TF-IDF, {len(self.vocab_list)} terms)")

    def _query_vector(self, query: str) -> np.ndarray:
        tokens = tokenize(query)
        vec = np.zeros(len(self.vocab_list))
        for t in tokens:
            if t in self.vocab_idx:
                vec[self.vocab_idx[t]] = self.idf.get(t, 0)
        return vec

    def retrieve(self, query: str, top_k: int = 4) -> List[str]:
        qvec = self._query_vector(query)
        if np.linalg.norm(qvec) == 0:
            return self.documents[:top_k]

        # Cosine similarity
        norms = np.linalg.norm(self.doc_matrix, axis=1)
        norms[norms == 0] = 1e-10
        scores = self.doc_matrix.dot(qvec) / (norms * np.linalg.norm(qvec))
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self.documents[i] for i in top_indices]

    def retrieve_for_topics(self, topics: List[str], top_k_each: int = 3) -> str:
        seen = set()
        combined = []
        for topic in topics:
            for doc in self.retrieve(topic, top_k=top_k_each):
                if doc not in seen:
                    seen.add(doc)
                    combined.append(f"[Topic: {topic}]\n{doc}")
        return "\n\n---\n\n".join(combined)


class NEPQARetriever:

    def __init__(self, nepqa_text: str):
        chunks = chunk_by_section(nepqa_text)
        self._retriever = TFIDFRetriever(chunks)

    def retrieve(self, query: str, top_k: int = 4) -> List[str]:
        return self._retriever.retrieve(query, top_k)

    def retrieve_for_topics(self, topics: List[str], top_k_each: int = 3) -> str:
        return self._retriever.retrieve_for_topics(topics, top_k_each)
