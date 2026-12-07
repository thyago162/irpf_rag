"""Gera os embeddings dos chunks e grava no Postgres (pgvector).

Uso: uv run embed.py
Pré-requisitos: docker compose up -d (banco) e Ollama rodando com nomic-embed-text.
"""
import json
import os
from pathlib import Path

import httpx
import psycopg

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DB_URL = os.getenv("DB_URL", "postgresql://rag:rag@localhost:5432/rag_irpf")
MODELO = "nomic-embed-text"
LOTE = 32  # quantos textos por chamada ao Ollama

# O nomic-embed-text foi treinado com prefixos de tarefa:
# documentos usam "search_document: " e perguntas usam "search_query: ".
PREFIXO_DOC = "search_document: "


def gerar_embeddings(textos: list[str]) -> list[list[float]]:
    """Manda um lote de textos ao Ollama e devolve um vetor (768 números) por texto."""
    resp = httpx.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": MODELO, "input": [PREFIXO_DOC + t for t in textos]},
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def para_pgvector(vetor: list[float]) -> str:
    """O pgvector aceita o vetor como texto no formato '[0.1,0.2,...]'."""
    return "[" + ",".join(str(x) for x in vetor) + "]"


def main() -> None:
    chunks = json.loads(Path("dados/chunks.json").read_text(encoding="utf-8"))
    print(f"{len(chunks)} chunks para processar")

    with psycopg.connect(DB_URL) as conn:
        for inicio in range(0, len(chunks), LOTE):
            lote = chunks[inicio : inicio + LOTE]
            vetores = gerar_embeddings([c["texto"] for c in lote])

            with conn.cursor() as cur:
                for chunk, vetor in zip(lote, vetores):
                    # ON CONFLICT: se rodar de novo, atualiza em vez de duplicar
                    cur.execute(
                        """
                        INSERT INTO chunks (numero, parte, pergunta, texto, embedding)
                        VALUES (%s, %s, %s, %s, %s::vector)
                        ON CONFLICT (numero, parte) DO UPDATE
                        SET pergunta = EXCLUDED.pergunta,
                            texto = EXCLUDED.texto,
                            embedding = EXCLUDED.embedding
                        """,
                        (chunk["numero"], chunk["parte"], chunk["pergunta"],
                         chunk["texto"], para_pgvector(vetor)),
                    )
            conn.commit()  # grava lote a lote: se cair no meio, o que já foi fica salvo
            print(f"  {min(inicio + LOTE, len(chunks))}/{len(chunks)}")

    print("Pronto!")


if __name__ == "__main__":
    main()
