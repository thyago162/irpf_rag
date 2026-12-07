import json
import re
from pathlib import Path

PADRAO_PERGUNTA = re.compile(r"^(\d{3})\s*[—–-]\s*", re.MULTILINE)
LINHA_SO_NUMERO = re.compile(r"^\s*\d+\s*$", re.MULTILINE)
RETORNO_SUMARIO = re.compile(r"^\s*Retorno ao sumário\s*$", re.MULTILINE)
LIMITE_RESPOSTA = 4500

def extrair_perguntas(texto: str) -> list[dict]:
    marcas = list(PADRAO_PERGUNTA.finditer(texto))
    perguntas = []
    
    for i, marca in enumerate(marcas):
        inicio = marca.end()
        fim = marcas[i + 1].start() if i + 1 < len(marcas) else len(texto)
        bloco = LINHA_SO_NUMERO.sub("", texto[inicio:fim])
        bloco = RETORNO_SUMARIO.sub("", bloco)
        bloco = bloco.replace("\x0c", "")
        
        pos = bloco.find("?")
        if pos == -1:
            pergunta, resposta = bloco, ""
        else:
            pergunta, resposta = bloco[: pos + 1], bloco[pos + 1 :]
        
        if resposta and  len(resposta) > LIMITE_RESPOSTA:
            caixas = []
            atual = ""
            respostas = resposta.split("\n\n")
            for res in respostas:
                chunk = res.strip()
                if not chunk:
                    continue
                
                if atual and len(atual) + len(chunk) > LIMITE_RESPOSTA:
                    caixas.append(atual)
                    atual = ""
                
                atual = chunk if len(atual) == 0 else atual + "\n\n" + chunk
                
            if atual:
                caixas.append(atual)
            
            for i, caixa in enumerate(caixas, start=1):
                perguntas.append(criar_registro(
                    numero=int(marca.group(1)),
                    pergunta=" ".join(pergunta.split()),
                    resposta=caixa,
                    parte=i
                ))
                
        else:
            perguntas.append(criar_registro(
                numero=int(marca.group(1)),
                pergunta=" ".join(pergunta.split()),
                resposta=resposta.strip(),
                parte=1
            ))
            
    return perguntas

def criar_registro(numero: int, pergunta: str, resposta: str, parte: int = 1) -> dict:
    return {
        "numero": numero,
        "pergunta": pergunta,
        "resposta": resposta,
        "parte": parte,
        "texto": pergunta + "\n\n" + resposta
    }

if __name__ == "__main__":
    texto = Path("dados/irpf.txt").read_text(encoding="utf-8")
    perguntas = extrair_perguntas(texto)

    print(f"Total: {len(perguntas)}")
 

    Path("dados/chunks.json").write_text(
        json.dumps(perguntas, ensure_ascii=False, indent=2), encoding="utf-8"
    )