"""Busca os chunks mais parecidos com uma pergunta (top-k por distância de cosseno).

Uso: uv run search.py "Preciso declarar meu carro?"
"""
import json
import os
import sys

from pathlib import Path
import httpx
import psycopg

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DB_URL = os.getenv("DB_URL", "postgresql://rag:rag@localhost:5432/rag_irpf")
MODELO = "bge-m3"
PREFIXO_QUERY = ""  # bge-m3 não usa prefixo (o nomic usava "search_query: ")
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
    texto = Path("dados/perguntas.json").read_text(encoding="utf-8")
    perguntas = json.loads(texto)
    resultado = []
    for pergunta in perguntas:
        print(f"Pergunta: {pergunta["pergunta"]}\n")
        numeros = set()
        for numero, parte, texto_pergunta, sim in buscar(pergunta["pergunta"]):
            numeros.add(numero)
            
        resultado.append({"pergunta": pergunta["pergunta"],"gabarito": pergunta["esperado"], "resultado": list(numeros)})
    
    Path("dados/gabarito.json").write_text(
        json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8"
    )
        
        