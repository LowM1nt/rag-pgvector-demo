"""Testes do núcleo de RAG — só biblioteca padrão (unittest).

Rodar:  python3 -m unittest discover -s tests -v
"""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.embeddings import TfidfEmbedder, cosine, tokenize
from app.sample_data import DOCUMENTS
from app.store import VectorStore, chunk_text


class TestTokenize(unittest.TestCase):
    def test_remove_acentos_e_stopwords(self):
        self.assertEqual(tokenize("Automação com agentes de IA"),
                         ["automacao", "agentes"])

    def test_texto_vazio(self):
        self.assertEqual(tokenize(""), [])


class TestEmbeddings(unittest.TestCase):
    def test_vetor_normalizado(self):
        embedder = TfidfEmbedder().fit(["gato preto dorme", "cachorro corre"])
        vector = embedder.embed("gato dorme")
        norm = sum(v * v for v in vector.values()) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=6)

    def test_cosseno_texto_igual_eh_um(self):
        embedder = TfidfEmbedder().fit(["busca vetorial rapida"])
        vector = embedder.embed("busca vetorial rapida")
        self.assertAlmostEqual(cosine(vector, vector), 1.0, places=6)

    def test_cosseno_sem_sobreposicao_eh_zero(self):
        embedder = TfidfEmbedder().fit(["gato preto", "aviao azul"])
        self.assertEqual(cosine(embedder.embed("gato"), embedder.embed("aviao")), 0.0)


class TestChunking(unittest.TestCase):
    def test_texto_curto_um_chunk(self):
        self.assertEqual(chunk_text("oi mundo"), ["oi mundo"])

    def test_texto_longo_quebra_com_sobreposicao(self):
        text = ". ".join(f"Frase numero {i} sobre busca vetorial" for i in range(40)) + "."
        chunks = chunk_text(text, max_chars=200, overlap=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 220 for c in chunks))


    def test_parametros_invalidos_nao_perdem_texto_em_silencio(self):
        with self.assertRaises(ValueError):
            chunk_text("texto longo", max_chars=0)
        with self.assertRaises(ValueError):
            chunk_text("texto longo", max_chars=10, overlap=10)


class TestVectorStore(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore()
        self.store.index(DOCUMENTS)

    def test_busca_encontra_documento_certo(self):
        hits = self.store.search("como o pgvector busca vetores no postgres?")
        self.assertTrue(hits)
        self.assertEqual(hits[0].doc_id, "doc-pgvector")

    def test_busca_com_acento_e_sem_acento(self):
        com = self.store.search("automação com agentes")
        sem = self.store.search("automacao com agentes")
        self.assertEqual(com[0].doc_id, sem[0].doc_id)

    def test_pergunta_fora_do_tema_nao_inventa(self):
        result = self.store.answer("qual a receita de bolo de cenoura?")
        self.assertEqual(result["sources"], [])

    def test_top_k_invalido_retorna_vazio(self):
        self.assertEqual(self.store.search("pgvector", top_k=-1), [])
        self.assertEqual(self.store.search("pgvector", top_k=0), [])

    def test_min_score_invalido_nao_filtra_em_silencio(self):
        for min_score in (-0.1, 1.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                self.store.search("pgvector", min_score=min_score)

    def test_index_vazio_ou_em_branco_preserva_indice_atual(self):
        chunks_antes = len(self.store.chunks)
        with self.assertRaises(ValueError):
            self.store.index([])
        with self.assertRaises(ValueError):
            self.store.index([{"id": "x", "title": "Doc", "text": "   "}])
        self.assertEqual(len(self.store.chunks), chunks_antes)
        self.assertTrue(self.store.search("como o pgvector busca vetores?"))

    def test_resposta_cita_fontes(self):
        result = self.store.answer("o que é chunking?")
        self.assertTrue(result["sources"])
        self.assertIn("Chunking", result["answer"])


if __name__ == "__main__":
    unittest.main()
