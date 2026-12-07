import json
from pathlib import Path

TOTAL_PERGUNTAS = 745

def _checking_sequence_content(dados: list[dict]) -> None:
    """Função interna para validar cada chunk."""
    erros = []
    for esperado, item in enumerate(dados, start=1):
        numero_atual = item.get("numero")
        resposta = item.get("resposta", "").strip()
        pergunta = item.get("pergunta", "").strip()
        
        if numero_atual != esperado:
            erros.append(f"Erro na sequência: esperado {esperado}, encontrou {numero_atual}")
        
        if not resposta:
            erros.append(f"A pergunta {numero_atual} está com a resposta vazia")
        
        if not pergunta:
            erros.append(f"A pergunta número {numero_atual} está vazia")

    if erros:
        for erro in erros:
            print(f"{erro}\n")
        
        raise ValueError("Erros encontrados.")

def tamanho(item):
    return len(item["pergunta"]) + len(item["resposta"])


def checking_chunks():
    texto = Path("dados/chunks.json").read_text(encoding="utf-8")
    dados = json.loads(texto)
    
    if len(dados) != TOTAL_PERGUNTAS:
        raise ValueError(f"O total de perguntas ({len(dados)}) não bate com o esperado ({TOTAL_PERGUNTAS}).")
    
    if dados[-1]["numero"] != TOTAL_PERGUNTAS:
        raise ValueError(f"Pergunta {TOTAL_PERGUNTAS} não encontrada")

    _checking_sequence_content(dados)
    
    for item in sorted(dados, key=tamanho, reverse=True)[:5]:
        print(f"Pergunta {item['numero']} com tamanho {tamanho(item)}")
        
    
    resultado = next((item for item in dados if item["numero"] == 639), None)
    primeiros_30 = resultado["resposta"][:300]
    ultimos_30 = resultado["resposta"][-300:]
    
    print(f"\n{primeiros_30}")
    print(f"\n{ultimos_30}")

if __name__ == "__main__":
    checking_chunks()