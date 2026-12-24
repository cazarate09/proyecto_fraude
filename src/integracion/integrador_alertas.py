from src.nlp.alert_classifier_hf import ClasificadorAlertasHF
import pandas as pd

class IntegradorAlertasFraude:
    """
    Combina el analisis NLP del mensaje/alerta con el puntaje de riesgo
    transaccional para asignar una prioridad operativa final.
    """
    PALABRAS_EMERGENCIA = [
        'auxilio', 'socorro', 'vaciando', 'vaciar', 'clonaron', 'hackearon', 'robaron', 'congelen', 'bloqueen',
        'no reconozco', 'no reconosco', 'no autoricé', 'no autorice', 'sin permiso', 'sin mi permiso',
        'sin autorización', 'sin autorizacion', 'sin mi autorización', 'sin mi autorizacion',  'yo no fui', 
        'no fui yo', 'otro dispositivo', 'no estoy en', 'alerta de compra'

    ]

    def __init__(self, 
                 clasificador_nlp: ClasificadorAlertasHF, #| None = None,
                 umbral_tx_critico: float = 0.8, 
                 umbral_tx_revision: float = 0.5, 
                 umbral_confianza_revision_nlp: float = 0.55,
                 umbral_tx_min_revision_nlp: float = 0.25
                 ):
        self.nlp = clasificador_nlp #if clasificador_nlp else ClasificadorAlertasHF()
        self.umbral_tx_critico = umbral_tx_critico
        self.umbral_tx_revision = umbral_tx_revision
        self.umbral_confianza_revision_nlp = umbral_confianza_revision_nlp
        self.umbral_tx_min_revision_nlp = umbral_tx_min_revision_nlp
    
    def _decidir_prioridad(self, mensaje: str, score_transaccional: float,
                           resultado_nlp: dict) -> dict:
        texto_limpio = mensaje.lower()
        disparar_regla_urgencia = any(
            clave in texto_limpio for clave in self.PALABRAS_EMERGENCIA
        )
        score_tx = float(score_transaccional)
        categoria_nlp = resultado_nlp.get('categoria_nlp', 'NORMAL')
        confianza_nlp = float(resultado_nlp.get('confianza_nlp', 0.0))
        escalamiento_nlp = bool(
            resultado_nlp.get(
                'escalamiento_nlp',
                (categoria_nlp == 'URGENTE_FRAUDE') and (confianza_nlp >= self.nlp.umbral_urgencia),
            )
        )

        es_critico = (
            escalamiento_nlp or disparar_regla_urgencia or (score_tx >= self.umbral_tx_critico)
        )

        es_revision = (
            (categoria_nlp == 'URGENTE_FRAUDE')
            and (confianza_nlp >= self.umbral_confianza_revision_nlp)
            and (score_tx >= self.umbral_tx_min_revision_nlp)
        )

        if es_critico: 
            prioridad = 'CRÍTICO'
            accion = 'Bloqueo preventivo y contactar al cliente de inmediato'
        elif (score_tx >= self.umbral_tx_revision) or es_revision:
            prioridad = 'REVISAR'
            accion = 'Enviar a cola de revisión del analista de fraude'
        else:
            prioridad = 'BAJO'
            accion = 'Registrar sin escalamiento'

        return {
            'mensaje' : mensaje,
            'score_transaccion' : round(score_tx, 4),
            'categoria_nlp' : categoria_nlp,
            'confianza_nlp' : confianza_nlp,
            'escalamiento_nlp' : escalamiento_nlp,
            'disparo_regla_urgencia' : disparar_regla_urgencia,
            'prioridad_final' : prioridad,
            'accion_recomendada' : accion,
        }


    def evaluar_alerta(self, id_alerta: str, mensaje: str, score_transaccional: float) -> dict:
        resultado_nlp = self.nlp.analizar([mensaje])[0]
        decision = self._decidir_prioridad(mensaje, score_transaccional, resultado_nlp)
        return {'id_alerta' : id_alerta, **decision}
    
        
    def evaluar_lote(self, alertas: list[dict]) -> list[dict]:
        """
        Espera elementos con claves: 'id_alerta', 'mensaje', 'score_transaccional'.
        """
        if not alertas:
            return []

        mensaje = [item['mensaje'] for item in alertas] 
        resultado_nlp = self.nlp.analizar(mensaje)

        salida = []
        for item, res_nlp in zip(alertas, resultado_nlp):
            decision = self._decidir_prioridad(
                mensaje = item['mensaje'],
                score_transaccional = item['score_transaccional'],
                resultado_nlp = res_nlp,
            )
            salida.append({'id_alerta' : item['id_alerta'], **decision})
        
        return salida

    

        
            