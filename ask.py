"""RAG completo: busca os trechos e pede a um LLM uma resposta citando as perguntas da Receita.

Uso: uv run ask.py "Meu carro foi roubado e comprei outro com o seguro, como declaro?"
Pré-requisitos: banco com os embeddings (embed.py) e `ollama pull qwen2.5:7b`.
"""
import os
import sys

import httpx
import psycopg

from search import DB_URL, OLLAMA_URL, embedding_da_pergunta

MODELO_GERACAO = os.getenv("MODELO_GERACAO", "qwen2.5:7b")
TOP_K = 4
LIMIAR = 0.6


PROMPT_SISTEMA = """
    Você é um assistente que tira dúvidas sobre o Imposto de Renda usando o documento oficial Perguntas e Respostas IRPF da Receita Federal.
    Siga estas regras:
    1. Se os trechos tratarem só de um caso específico e a pergunta for mais ampla do que os trechos, comece a resposta com esta frase: 
        "Os trechos encontrados tratam apenas de [caso]. Não encontrei informação sobre outros casos." 
        Exemplo: pergunta "Como declarar investimentos?", trechos só sobre exterior →
        "Os trechos encontrados tratam apenas de investimentos no exterior. Não encontrei informação sobre outros casos."
    2. Use apenas os trechos fornecidos no contexto para responder.
    3. Nunca use conhecimento próprio e nunca invente prazos, alíquotas ou regras.
    4. Cite o número da pergunta de onde tirou cada informação.
    6. Responda em português, de forma clara e simples.
    7. Se não houver trechos suficientes, diga "Não encontrei informação sobre isso no documento."
    Exemplo de citação: 'De acordo com a pergunta 123, ....'
    Seja conciso e direto, evitando informações irrelevantes.
"""

def buscar_trechos(pergunta: str, k: int = TOP_K) -> list[tuple]:
    """Igual ao search.py, mas também traz o TEXTO de cada chunk (o escritor precisa dele)."""
    vetor = embedding_da_pergunta(pergunta)
    with psycopg.connect(DB_URL) as conn:
        return conn.execute(
            """
            SELECT numero, parte, texto, 1 - (embedding <=> %s::vector) AS similaridade
            FROM chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (vetor, vetor, k),
        ).fetchall()


def montar_contexto(trechos: list[tuple]) -> tuple[str, list[tuple]]:
    """Formata os trechos com um cabeçalho que o modelo pode citar."""
    blocos = []
    trechos_validados = []
    for numero, parte, texto, sim in trechos:
        if sim < LIMIAR:
            continue
        blocos.append(f"[Pergunta {numero:03d}, parte {parte}]\n{texto}")
        trechos_validados.append((numero, parte, texto, sim))
    
    return "\n\n---\n\n".join(blocos), trechos_validados


def perguntar(pergunta: str) -> tuple[str, list[tuple]]:
    trechos = buscar_trechos(pergunta)
    contexto, trechos_validados = montar_contexto(trechos)

    if not contexto:
        return "Resposta não encontrada no documento.", trechos_validados

    resp = httpx.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": MODELO_GERACAO,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": PROMPT_SISTEMA},
                {"role": "user", "content": f"Trechos:\n\n{contexto}\n\nPergunta: {pergunta}"},
            ],
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"], trechos_validados


if __name__ == "__main__":
    pergunta = " ".join(sys.argv[1:]) or "Meu carro foi roubado e comprei outro com o seguro, como declaro?"
    resposta, trechos = perguntar(pergunta)

    print(f"Pergunta: {pergunta}\n")
    print(resposta)
    if trechos:
        print("\nTrechos usados:")
        for numero, parte, _texto, sim in trechos:
            print(f"  [{sim:.3f}] Pergunta {numero:03d} (parte {parte})")
