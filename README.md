# RAG + pgvector — busca semântica local

Demo pessoal de estudo de **RAG** (Retrieval-Augmented Generation) que roda
**100% local, sem API paga e sem chave**: chunking de documentos, vetores
TF-IDF, ranking por similaridade de cosseno e resposta extrativa com fonte
citada. O schema do **pgvector** (PostgreSQL + índice HNSW) está incluído
para a versão de produção, com embedding denso de um modelo de verdade.

> **Demo no navegador:** https://lowm1nt.github.io/rag-pgvector-demo/
> (a mesma lógica, em JavaScript puro, sobre 5 documentos de exemplo)

## Como funciona

1. **Chunking** — documentos viram pedaços de ~420 caracteres, com
   sobreposição e corte preferencial no fim das frases (`app/store.py`).
2. **Vetor** — cada pedaço vira um vetor TF-IDF normalizado
   (`app/embeddings.py`). Termos raros valem mais; acento não importa
   ("automação" casa com "automacao").
3. **Busca** — a pergunta também vira vetor e os trechos mais próximos
   por cosseno voltam com score. Pergunta fora do tema retorna vazio —
   o sistema prefere dizer "não sei" a inventar.
4. **Resposta** — extrativa: só trechos reais, com a fonte citada.
   Num RAG completo, esses trechos iriam no prompt de um LLM.

## Rodar

Testes (só biblioteca padrão, sem instalar nada):

```bash
python3 -m unittest discover -s tests -v
```

API (FastAPI):

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# POST /ask    {"query": "como o pgvector busca vetores?"}
# POST /search {"query": "o que é chunking?", "top_k": 3}
# POST /index  [{"id": "1", "title": "Doc", "text": "..."}]
# GET  /health
```

Painel web (estático, sem build): abra `web/index.html` ou sirva a pasta
`web/` com qualquer servidor de arquivos.

Banco com pgvector (opcional, para testar o schema):

```bash
docker compose up -d   # pgvector/pgvector:pg16, schema em db/schema.sql
```

## Estrutura

```
app/embeddings.py   tokenização, TF-IDF, cosseno
app/store.py        chunking, índice em memória, busca e resposta
app/sample_data.py  5 documentos de exemplo (fictícios)
app/main.py         API FastAPI (/health, /index, /search, /ask)
db/schema.sql       PostgreSQL + pgvector + índice HNSW
web/                painel da demo (HTML/CSS/JS, padrão visual Releasy)
tests/test_rag.py   testes do núcleo (unittest)
```

## O que aprendi

- O coração do RAG não é o LLM: é a **qualidade da recuperação**.
  Chunking ruim ou embedding ruim = contexto errado = resposta errada,
  por melhor que seja o modelo.
- TF-IDF é um ótimo "embedding de brinquedo": transparente, grátis e
  suficiente para entender o fluxo vetor → cosseno → ranking antes de
  plugar um modelo denso.
- pgvector evita um banco vetorial separado: documentos e embeddings
  moram no mesmo PostgreSQL, e o índice HNSW mantém a busca rápida.
- Resposta com **fonte citada** e "não sei" honesto valem mais que uma
  resposta bonita inventada.

## Limitações (de propósito)

- TF-IDF não entende sinônimo ("carro" ≠ "automóvel"); um modelo de
  embeddings resolve isso — a troca é isolada em `app/embeddings.py`.
- Índice em memória: reiniciar a API reindexa os documentos de exemplo.
  Persistência de verdade é o `db/schema.sql`.
- Sem LLM: a resposta é extrativa. Gerar texto a partir dos trechos é o
  próximo passo natural.

Projeto pessoal de estudo, sem dados reais de ninguém. Licença MIT.
