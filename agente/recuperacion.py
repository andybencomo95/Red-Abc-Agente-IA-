"""Spanish BM25 retrieval over the citation-ready RAG corpus (S6 source of truth).

Standard library only. Deterministic: same corpus and query always produce the same ranking.
"""
import json
import math
import re
import unicodedata
from pathlib import Path

CORPUS = Path(__file__).resolve().parents[2] / "agente-datos" / "rag" / "corpus.jsonl"
K1 = 1.5
B = 0.75
TOKEN_MIN_LEN = 3


def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def tokenize(text):
    text = strip_accents(text.lower())
    return [t for t in re.split(r"[^a-z0-9]+", text) if len(t) >= TOKEN_MIN_LEN]


class Recuperador:
    def __init__(self, corpus_path=CORPUS):
        self.chunks = []
        with open(corpus_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    self.chunks.append(json.loads(line))
        self.docs = [tokenize(c["titulo"] + " " + c["texto"]) for c in self.chunks]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_len) / max(1, len(self.doc_len))
        self.tf = []
        self.df = {}
        for doc in self.docs:
            counts = {}
            for tok in doc:
                counts[tok] = counts.get(tok, 0) + 1
            self.tf.append(counts)
            for tok in counts:
                self.df[tok] = self.df.get(tok, 0) + 1
        self.n_docs = len(self.docs)

    def _idf(self, term):
        n = self.df.get(term, 0)
        return math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))

    def buscar(self, pregunta, k=5):
        terms = tokenize(pregunta)
        scores = []
        for i, counts in enumerate(self.tf):
            score = 0.0
            for term in terms:
                f = counts.get(term, 0)
                if f == 0:
                    continue
                denom = f + K1 * (1 - B + B * self.doc_len[i] / max(1e-9, self.avgdl))
                score += self._idf(term) * f * (K1 + 1) / denom
            if score > 0:
                scores.append((score, self.chunks[i]["id"], self.chunks[i]))
        scores.sort(key=lambda s: (-s[0], s[1]))
        return [{"score": round(s, 4), "chunk": c} for s, _, c in scores[:k]]