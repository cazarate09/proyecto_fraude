import math
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai


def _similitud_coseno(vector_a: list[float], vector_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))
    if  norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)

class KnowledgeBaseRAG:
    """
    Base de conocimiento documental para recuperar políticas antifraude
    relevantes ante una alerta o consulta de investigación.
    """
    """
    def __init__(self, texto_politicas: str):
        self.chunks = self._fragmentar_por_secciones(texto_politicas)
        self.vectorizer = TfidfVectorizer(lowercase = True)
        self.matriz_chunks = self.vectorizer.fit_transform(
            [c['contenido'] for c in self.chunks] 
        )
    """
    def __init__(self, texto_politicas: str, model_name: str = 'gemini-embedding-001',
                 api_key: str | None = None):
        self.model_name = model_name
        resolved_key = api_key or os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')
        self.client = genai.Client(api_key = resolved_key) if resolved_key else genai.Client()

        self.politicas = self._parsear_politicas(texto_politicas)
        self._embeddings_politicas = self._indexar_politicas()    

    def _parsear_politicas(self, texto: str) -> list[dict]:
        bloques = re.split(r'(?m)^##\s+', texto.strip())
        chunks = []
        contador = 0
        politicas = []
        idx = 1
        for bloque in bloques:
            #bloque = bloque.strip()
            limpio = bloque.strip()
            #if not bloque:
            if not limpio:
                continue

            primera_linea = limpio.splitlines()[0].strip()

            # Ignora el título/introducción general del documento si no es una política
            if primera_linea.startswith('#') and 'POL-' not in limpio:
                continue

            contador += 1
            titulo = primera_linea.lstrip('#').strip() 
            chunks.append(
                {
                    'id_chunk' : f'{contador:02d}',
                    'titulo' : titulo,
                    'contenido' : limpio
                }
            )
        return chunks
            #lineas = bloque.splitlines()
            #titulo = lineas[0].strip()
            #contenido = '\n'.join(lineas[1:]).strip()
            #if titulo or contenido:
                #politicas.append(
                    #{
                        #'id_chunk' : f'{idx:02d}',
                        #'titulo' : titulo,
                        #'contenido' : contenido
                    #}
                #)
                #idx += 1
        #return politicas

    def _embed_texto(self, texto: str) -> list[float]:
        resp = self.client.models.embed_content(
            model = self.model_name,
            contents = texto
        )
        return list(resp.embeddings[0].values)

    def _indexar_politicas(self) -> list[list[float]]:
        vectores = []
        for pol in self.politicas:
            texto_indexable = f'{pol['titulo']}\n{pol['contenido']}'
            vectores.append(self._embed_texto(texto_indexable))
        return vectores

    @staticmethod
    def _fragmentar_por_secciones(texto: str) -> list[dict]:
        bloques = re.split(r'\n(?=##\s+)', texto.strip())
        chunks = []
        for idx, bloque in enumerate(bloques, start = 1):
            limpio = bloque.strip()
            if not limpio:
                continue
            primera_linea = limpio.splitlines()[0].replace('##', '').strip()
            chunks.append(
                {
                    'id_chunk' : f'CHUNK-{idx: 02d}',
                    'titulo' : primera_linea,
                    'contenido' : limpio
                }
            )
        return chunks

    def buscar_politicas(self, consultas: str, top_k: int = 1) -> list[dict]:
        if not consultas.strip() or not self.politicas:
            return []
        
        #vector_consulta = self.vectorizer.transform([consultas])
        
        vector_consulta = self._embed_texto(consultas.strip())

        #similitudes = cosine_similarity(vector_consulta, self.matriz_chunks).flatten()
        #indices_ordenados = similitudes.argsort()[::-1][:top_k]

        resultados = []
        for politica, vector_politica in zip(self.politicas, self._embeddings_politicas):
            similitud = _similitud_coseno(vector_consulta, vector_politica)
            resultados.append({
                'id_chunk' : politica['id_chunk'],
                'titulo' : politica['titulo'],
                'contenido' : politica['contenido'],
                'similitud' : round(similitud, 4)
            }
            )
        resultados.sort(key = lambda x: x['similitud'], reverse = True)
        return resultados[: top_k]
        """
        }for idx in indices_ordenados:
            resultados.append(
                {
                    'id_chunk' : self.chunks[idx]['id_chunk'],
                    'titulo' : self.chunks[idx]['titulo'],
                    'similitud' : round(float(similitudes[idx]), 4),
                    'contenido' : self.chunks[idx]['contenido'],
                }
            )

        return resultados
        """