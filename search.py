"""Busca os chunks mais parecidos com uma pergunta (top-k por distância de cosseno).

Uso: uv run search.py "Preciso declarar meu carro?"
"""
import os
import sys

import httpx
import psycopg

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DB_URL = os.getenv("DB_URL", "postgresql://rag:rag@localhost:5432/rag_irpf")
MODELO = "nomic-embed-text"
PREFIXO_QUERY = "search_query: "  # perguntas usam o prefixo de consulta
TOP_K = 4


def embedding_da_pergunta(pergunta: str) -> str:
    resp = httpx.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": MODELO, "input": PREFIXO_QUERY + pergunta},
        timeout=60,
    )
    resp.raise_for_status()
    vetor = resp.json()["embeddings"][0]
    return "[" + ",".join(str(x) for x in vetor) + "]"


def buscar(pergunta: str, k: int = TOP_K) -> list[tuple]:
    vetor = embedding_da_pergunta(pergunta)
    with psycopg.connect(DB_URL) as conn:
        # <=> é a distância de cosseno do pgvector (0 = idêntico).
        # Similaridade = 1 - distância.
        return conn.execute(
            """
            SELECT numero, parte, pergunta, 1 - (embedding <=> %s::vector) AS similaridade
            FROM chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (vetor, vetor, k),
        ).fetchall()


if __name__ == "__main__":
    pergunta = " ".join(sys.argv[1:]) or "Preciso declarar meu carro?"
    print(f"Pergunta: {pergunta}\n")
    for numero, parte, texto_pergunta, sim in buscar(pergunta):
        print(f"[{sim:.3f}] Pergunta {numero:03d} (parte {parte}): {texto_pergunta}")
