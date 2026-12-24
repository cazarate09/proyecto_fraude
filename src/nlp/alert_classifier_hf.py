from transformers import pipeline
import pandas as pd



class ClasificadorAlertasHF:
    """
    Clasificador de alertas o reclamos de clientes mediante un modelo Transformer
    de Hugging Face (zero-shot classification).
    """
    MAPA_DEFECTO = {
        'Reporte urgente de fraude, robo, acceso no autorizado o solicitud inmediata de bloqueo': 'URGENTE_FRAUDE', 
        #"El cliente reporta un fraude, robo, movimiento no autorizado o pide ayuda urgente": "URGENTE_FRAUDE",
        "El cliente hace una consulta rutinaria, revisa su extracto o pide informacion normal": "NORMAL",
        #'Consulta cotidiana, duda sobre movimientos, cobros, saldos o trámites bancarios' : 'NORMAL'
    }
    
    def __init__(self, 
                 model_name: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", 
                 mapa_etiquetas: dict[str, str] | None = None, 
                 umbral_urgencia: float = 0.6):
        #print(f'[HF NLP] Cargando modelo {model_name}...')
        self.clf = pipeline('zero-shot-classification', model = model_name)
        self.mapa_etiquetas = mapa_etiquetas if mapa_etiquetas else self.MAPA_DEFECTO
        self.umbral_urgencia = umbral_urgencia

        #self.mapa_etiquetas = {
            #'fraude urgente, robo, transferencia no autorizada o reclamo grave' : 'URGENTE_FRAUDE',
            #'consulta normal, revisión de extracto, saldo o movimiento habitual' : 'NORMAL' 
        #    "El cliente reporta un fraude, robo, movimiento no autorizado o pide ayuda urgente": "URGENTE_FRAUDE",
        #    "El cliente hace una consulta rutinaria, revisa su extracto o pide informacion normal": "NORMAL",
        #}
    
    def clasificar(self, texto: str) -> dict:
        hipotesis = list(self.mapa_etiquetas.keys())
        salida = self.clf(texto, candidate_label = hipotesis, multi_label = False)
        mejor_hipotesis = salida['labels'][0]
        confianza = float(salida['scores'][0])
        categoria = self.mapa_etiquetas[mejor_hipotesis]
        escalamiento = (categoria == 'URGENTE_FRAUDE') and (confianza >= self.umbral_urgencia)
        return {
            'categoria_nlp' : categoria,
            'confianza' : round(confianza, 4),
            'escalamiento_nlp' : escalamiento 
        }

    def analizar(self, mensajes: list[str]) -> list[dict]:
        descripciones = list(self.mapa_etiquetas.keys())
        resultados = []
        for idx, mensaje in enumerate(mensajes, start = 1):
        #for mensaje in mensajes: 
            print(f'[HF NLP] Evaluando mensaje {idx} / {len(mensajes)}')
            salida = self.clf(mensaje, candidate_labels = descripciones, multi_label = False)
            #mejor_desc = str(salida['labels'][0])
            #mejor_cat = self.mapa_etiquetas[mejor_desc]
            #mejor_score = round(float(salida['scores'][0]), 4)
            

            
            detalle = {}
            for desc, score in zip(salida['labels'], salida['scores']):
                cat = self.mapa_etiquetas[str(desc)]
                valor = round(float(score), 4)
                detalle[cat] = max(detalle.get(cat, 0.0), valor) 

            mejor_cat, mejor_score = max(detalle.items(), key = lambda par: par[1])
            score_urgente = detalle.get('URGENTE_FRAUDE', 0.0)
            requiere_escalamiento = (
                mejor_cat == 'URGENTE_FRAUDE' and score_urgente >= self.umbral_urgencia 
            )
            resultados.append({
                'mensaje': mensaje,
                'categoria_nlp': mejor_cat,
                'confianza_nlp': mejor_score,
                'escalamiento_nlp' : requiere_escalamiento,
                'detalle_clases' : detalle,
            })
        return resultados
"""
if __name__ == '__main__':
    mensaje_prueba = [
        "Solo revisaba mi extracto mensual, gracias",
        "No autorice esta transferencia, por favor ayudenme urgente",
        'Tengo dudas sobre el cobro de cota de manejo de este mes'
    ]

    hf_analizador = ClasificadorAlertasHF(  model_name = 'MoritzLaurer/mDeBERTa-v3-base-mnli-xnli',
                                            mapa_etiquetas = None, 
                                            umbral_urgencia= 0.6)
    for mensaje in hf_analizador.analizar(mensaje_prueba):
        print(mensaje)
"""
            