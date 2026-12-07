import numpy as np
import requests

OLLAMA_URL = "http://localhost:11434/api/embed"
MODELO = "nomic-embed-text"
REGEX="^\d{3}\s*[—–-]\s*"

def gerar_embeddings(textos: list[str]) -> np.ndarray:
    """Manda uma lista de textos e recebe um vetor para cada um."""
    resposta = requests.post(OLLAMA_URL, json={"model": MODELO, "input": textos})
    resposta.raise_for_status()
    
    return np.array(resposta.json()["embeddings"])

def similaridade_cosseno(a: np.ndarray, b: np.ndarray) -> float:
    """1.0 = mesma direção (siginificado muito parecido); perto de 0 = sem relação."""
    return float(np.dot(a,b) / (np.linalg.norm(a) * np.linalg.norm(b)))


pergunta = "search_query: Posso deduzir despesas médicas no imposto de renda?"
frases = [
    "search_document: Gastos com médico e dentista são dedutíveis na declaração?",
    "search_document: Como declarar a venda de ações na bolsa?",
    "search_document: Qual o prazo para entregar a declaração do IR?",
    "search_document: Receita de bolo de cenoura com cobertura de chocolate",
]

vetores = gerar_embeddings([pergunta] + frases)
vetor_pergunta = vetores[0]

print(f"Pergunta: {pergunta}\n")
for frase, vetor in zip(frases, vetores[1:]):
    nota = similaridade_cosseno(vetor_pergunta, vetor)
    print(f"{nota:.3f}  {frase}")