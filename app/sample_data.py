"""Documentos de exemplo (fictícios) para a demo funcionar de cara."""

DOCUMENTS = [
    {
        "id": "doc-rag",
        "title": "O que é RAG",
        "text": (
            "RAG (Retrieval-Augmented Generation) combina busca com geração de texto. "
            "Antes de responder, o sistema busca os trechos mais relevantes numa base "
            "de documentos e entrega esses trechos como contexto para o modelo de "
            "linguagem. Isso reduz alucinação, porque a resposta fica ancorada em "
            "fontes reais, e permite atualizar o conhecimento sem retreinar o modelo."
        ),
    },
    {
        "id": "doc-pgvector",
        "title": "pgvector no PostgreSQL",
        "text": (
            "O pgvector é uma extensão do PostgreSQL que adiciona o tipo vector e "
            "operadores de distância, como o cosseno (<=>). Com um índice HNSW, a "
            "busca pelos vetores mais próximos continua rápida mesmo com milhões de "
            "linhas. A vantagem é manter documentos e embeddings no mesmo banco, sem "
            "precisar de um banco vetorial separado."
        ),
    },
    {
        "id": "doc-chunking",
        "title": "Chunking de documentos",
        "text": (
            "Chunking é quebrar documentos longos em pedaços menores antes de gerar "
            "os embeddings. Pedaços grandes diluem o assunto e pioram a busca; "
            "pedaços pequenos demais perdem contexto. Uma prática comum é usar "
            "trechos de algumas centenas de caracteres com uma pequena sobreposição "
            "entre eles, cortando de preferência no fim das frases."
        ),
    },
    {
        "id": "doc-embeddings",
        "title": "Embeddings e similaridade",
        "text": (
            "Um embedding transforma texto em um vetor de números que captura o "
            "significado. Textos parecidos geram vetores próximos, e a similaridade "
            "de cosseno mede esse ângulo entre vetores: perto de 1 é muito parecido, "
            "perto de 0 é assunto diferente. Modelos de embedding aprendem isso de "
            "grandes corpora; o TF-IDF usado nesta demo é uma aproximação clássica, "
            "transparente e sem custo de API."
        ),
    },
    {
        "id": "doc-automacao",
        "title": "Automação com agentes",
        "text": (
            "Agentes de IA automatizam tarefas repetitivas chamando ferramentas: "
            "ler uma planilha, consultar uma API, abrir um chamado. O desenho que "
            "funciona é separar o que é decisão do modelo do que é regra fixa do "
            "sistema, registrar cada ação em log e pedir confirmação humana antes "
            "de qualquer passo irreversível, como enviar uma mensagem ou apagar dados."
        ),
    },
]
