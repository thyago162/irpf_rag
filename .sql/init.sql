-- Habilita o tipo vector (pgvector)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id        SERIAL PRIMARY KEY,
    numero    INT  NOT NULL,          -- número da pergunta (1..745)
    parte     INT  NOT NULL DEFAULT 1, -- 1 se não foi dividida; 1, 2, 3... se foi
    pergunta  TEXT NOT NULL,          -- texto da pergunta (para citar e para contexto)
    texto     TEXT NOT NULL,          -- o que vira embedding: pergunta + pedaço da resposta
    embedding vector(768),            -- nomic-embed-text gera 768 números
    UNIQUE (numero, parte)            -- impede inserir o mesmo pedaço duas vezes
);

-- Com ~1.000 linhas, a busca exata (sem índice) já é rápida.
-- Índice HNSW fica para quando tiver muito mais dados.
