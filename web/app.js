// Demo no navegador: mesma lógica do núcleo em Python (app/).
// Chunking -> TF-IDF -> similaridade de cosseno. Sem servidor, sem chave.

const DOCUMENTOS = [
  { id: "doc-rag", title: "O que é RAG",
    text: "RAG (Retrieval-Augmented Generation) combina busca com geração de texto. Antes de responder, o sistema busca os trechos mais relevantes numa base de documentos e entrega esses trechos como contexto para o modelo de linguagem. Isso reduz alucinação, porque a resposta fica ancorada em fontes reais, e permite atualizar o conhecimento sem retreinar o modelo." },
  { id: "doc-pgvector", title: "pgvector no PostgreSQL",
    text: "O pgvector é uma extensão do PostgreSQL que adiciona o tipo vector e operadores de distância, como o cosseno (<=>). Com um índice HNSW, a busca pelos vetores mais próximos continua rápida mesmo com milhões de linhas. A vantagem é manter documentos e embeddings no mesmo banco, sem precisar de um banco vetorial separado." },
  { id: "doc-chunking", title: "Chunking de documentos",
    text: "Chunking é quebrar documentos longos em pedaços menores antes de gerar os embeddings. Pedaços grandes diluem o assunto e pioram a busca; pedaços pequenos demais perdem contexto. Uma prática comum é usar trechos de algumas centenas de caracteres com uma pequena sobreposição entre eles, cortando de preferência no fim das frases." },
  { id: "doc-embeddings", title: "Embeddings e similaridade",
    text: "Um embedding transforma texto em um vetor de números que captura o significado. Textos parecidos geram vetores próximos, e a similaridade de cosseno mede esse ângulo entre vetores: perto de 1 é muito parecido, perto de 0 é assunto diferente. Modelos de embedding aprendem isso de grandes corpora; o TF-IDF usado nesta demo é uma aproximação clássica, transparente e sem custo de API." },
  { id: "doc-automacao", title: "Automação com agentes",
    text: "Agentes de IA automatizam tarefas repetitivas chamando ferramentas: ler uma planilha, consultar uma API, abrir um chamado. O desenho que funciona é separar o que é decisão do modelo do que é regra fixa do sistema, registrar cada ação em log e pedir confirmação humana antes de qualquer passo irreversível, como enviar uma mensagem ou apagar dados." },
];

const STOPWORDS = new Set(["a","ao","aos","as","com","como","da","das","de","do","dos","e","em","eu","foi","for","is","isso","ja","mais","mas","na","nas","no","nos","o","of","os","ou","para","por","que","se","ser","the","to","um","uma","and","in","on"]);

function tokenizar(texto) {
  const limpo = texto.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
  return (limpo.match(/[a-z0-9]+/g) || []).filter((t) => t.length > 2 && !STOPWORDS.has(t));
}

function chunkText(texto, maxChars = 420, overlap = 60) {
  const text = texto.replace(/\s+/g, " ").trim();
  if (text.length <= maxChars) return text ? [text] : [];
  const chunks = [];
  let start = 0;
  while (start < text.length) {
    let end = Math.min(start + maxChars, text.length);
    if (end < text.length) {
      const cut = text.lastIndexOf(". ", end);
      if (cut > start + maxChars / 2) end = cut + 1;
    }
    chunks.push(text.slice(start, end).trim());
    if (end >= text.length) break;
    start = Math.max(end - overlap, start + 1);
  }
  return chunks.filter(Boolean);
}

// Índice: IDF do corpus + vetor normalizado por chunk.
const chunks = DOCUMENTOS.flatMap((doc) =>
  chunkText(doc.text).map((text) => ({ docId: doc.id, title: doc.title, text })));
const docFreq = new Map();
for (const chunk of chunks) {
  for (const term of new Set(tokenizar(chunk.text))) {
    docFreq.set(term, (docFreq.get(term) || 0) + 1);
  }
}
const idf = new Map([...docFreq].map(([term, freq]) =>
  [term, Math.log((chunks.length + 1) / (freq + 1)) + 1]));

function embed(texto) {
  const counts = new Map();
  for (const term of tokenizar(texto)) counts.set(term, (counts.get(term) || 0) + 1);
  const vector = new Map([...counts].map(([term, count]) =>
    [term, (1 + Math.log(count)) * (idf.get(term) || 1)]));
  const norm = Math.sqrt([...vector.values()].reduce((sum, v) => sum + v * v, 0));
  if (!norm) return new Map();
  return new Map([...vector].map(([term, v]) => [term, v / norm]));
}
for (const chunk of chunks) chunk.vector = embed(chunk.text);

function buscar(pergunta, topK = 3) {
  const query = embed(pergunta);
  return chunks
    .map((chunk) => {
      let score = 0;
      for (const [term, value] of query) score += value * (chunk.vector.get(term) || 0);
      return { ...chunk, score };
    })
    .filter((hit) => hit.score >= 0.05)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}

const entrada = document.getElementById("pergunta");
const resultado = document.getElementById("resultado");

function mostrar(pergunta) {
  const hits = buscar(pergunta);
  if (!hits.length) {
    resultado.innerHTML =
      '<div class="vazio">Não encontrei nada sobre isso nos documentos indexados — e prefiro dizer isso a inventar uma resposta.</div>';
    return;
  }
  resultado.innerHTML = hits.map((hit) => `
    <article class="trecho">
      <div class="trecho-cabeca">
        <h3>${hit.title}</h3>
        <span class="score">● score ${hit.score.toFixed(2)}</span>
      </div>
      <p>${hit.text}</p>
      <div class="barra"><div style="width:${Math.round(hit.score * 100)}%"></div></div>
    </article>`).join("");
}

document.getElementById("buscar").addEventListener("click", () => mostrar(entrada.value));
entrada.addEventListener("keydown", (event) => {
  if (event.key === "Enter") mostrar(entrada.value);
});

const SUGESTOES = [
  "como o pgvector busca vetores?",
  "o que é chunking?",
  "por que RAG reduz alucinação?",
  "automação com agentes",
  "receita de bolo de cenoura",
];
const atalhos = document.getElementById("atalhos");
for (const sugestao of SUGESTOES) {
  const botao = document.createElement("button");
  botao.type = "button";
  botao.textContent = sugestao;
  botao.addEventListener("click", () => { entrada.value = sugestao; mostrar(sugestao); });
  atalhos.appendChild(botao);
}

mostrar("como o pgvector busca vetores?");
entrada.value = "como o pgvector busca vetores?";
