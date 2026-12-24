from src.llm.gemini_client import GeminiLLMClient
from src.rag.base_conocimiento_rag import KnowledgeBaseRAG
import re

PALABRAS_TERCERO = re.compile(
    r'\b(familiar|familia|hermano|hermana|pareja|esposo|esposa|primo|prima|conocido|tercero|amigo)\b',
    re.IGNORECASE,
)

class AgenteFraude:
    
    """
    Orquestador modular que coordina la consulta a la base de políticas (RAG),
    la evaluación de reglas/herramientas según el caso y la síntesis con Gemini.
    """
    def __init__(self, rag: KnowledgeBaseRAG, llm_cliente: GeminiLLMClient,
                 umbral_similitud: float = 0.12, top_k: int = 1):
        self.rag = rag
        self.llm_cliente = llm_cliente
        self.umbral_similitud = umbral_similitud
        self.top_k = top_k

 
    def _construir_consulta_rag(self, alerta: dict) -> str:
        #prioridad = alerta.get('prioridad_final', 'REVISAR')
        #mensaje = alerta.get('mensaje', '')
        #score = alerta.get('score_transaccion', '')
        #return f'Prioridad; {prioridad}. Score: {score}. Caso: {mensaje}'
        mensaje = str(alerta.get('mensaje', '')).strip()
        prioridad = str(alerta.get('prioridad_final', '')).upper()
        if prioridad == 'BAJO':
            return f'Consulta operativa sin fraude: {mensaje}'
        return mensaje
        #return str(alerta.get('mensaje', '')).strip()

    def _herramientas_checklist_operativo(self, alerta: dict, politicas: list[dict],
                                          umbral_accion_politica: float = 0.65) -> list[str]:
        """
        Herramienta determinista (sin costo de LLM) para acciones rápidas/auditoría
        según prioridad y políticas encontradas.
        """
        acciones: list[str] = []
        prioridad = str(alerta.get('prioridad_final', '')).upper()
        
        if prioridad in {'CRITICO', 'CRÍTICO'}:
            acciones.append('Escalamiento prioritario: revisar bloqueo inmediato de tarjeta/sesión.')
        elif prioridad == 'REVISAR':
            acciones.append('Revisión manual: validar movimientos recientes y contexto del cliente.')
        else:
            acciones.append('Seguimiento estándar: registrar evidencia sin escalamiento urgente.')
            return acciones # En prioridad BAJO no agregamos acciones de escalamiento/fraude

        if not politicas:
            return acciones

        # Priorizamos la política más relevante (la primera tras ordenar por similitud)
        politica_principal = politicas[0]
        similitud_principal = float(politica_principal.get('similitud', 0.0))
        if similitud_principal < umbral_accion_politica:
            return acciones
        
        titulo_principal = str(politica_principal.get('titulo', ''))
        titulo_principal_lower = titulo_principal.lower()
        
        if 'POL-02' in titulo_principal or 'pérdida' in titulo_principal_lower or 'extravío' in titulo_principal_lower:
            acciones.append('Validar estado de tarjeta física y confirmar bloqueo preventivo.')
        elif 'POL-03' in titulo_principal or 'familiar' in titulo_principal_lower:
            acciones.append('Confirmar posible uso compartido de dispositivo, clave o sesión.')
        return acciones


    def ejecutar(self, alerta: dict) -> dict:
        
        consulta_rag = self._construir_consulta_rag(alerta)
        recuperadas = self.rag.buscar_politicas(consulta_rag, self.top_k)
        politicas_utiles = [p for p in recuperadas 
                            if p.get('similitud', 0.0) > self.umbral_similitud]
        politicas_utiles, desempate_aplicado, politica_rag_original = self.aplicar_desempate_critico(
                    alerta = alerta,
                    utiles = politicas_utiles,
                    margen_max = 0.03 
                )
        checklist = self._herramientas_checklist_operativo(alerta, politicas_utiles)
        analisis_llm = self.llm_cliente.analizar_alertas_con_rag(alerta, politicas_utiles)

        return {
            #'id_alerta' : alerta.get('id_alerta'),
            'consulta_rag': consulta_rag,
            'politica_rag_original' : politica_rag_original,
            'desempate_aplicado' : desempate_aplicado,
            'politicas_utiles' : politicas_utiles,
            'checklist_operativo' : checklist,
            'analisis_llm' : analisis_llm
        }


    def aplicar_desempate_critico(self, alerta: dict, utiles: list[dict], margen_max: float = 0.03) -> tuple[list[dict], bool, str | None]:
        politica_original = utiles[0].get('titulo') if utiles else None
        if not isinstance(alerta, dict) or len(utiles) < 2:
            return utiles, False, politica_original
        prioridad = str(alerta.get('prioridad_final', '')).upper()
        mensaje = str(alerta.get('mensaje', ''))
        if prioridad != 'CRÍTICO' or PALABRAS_TERCERO.search(mensaje):
            return utiles, False, politica_original

        top_1, top_2 = utiles[0], utiles[1]
        titulo_1 = str(top_1.get('titulo', ''))
        titulo_2 = str(top_2.get('titulo', ''))

        sim_1 = float(top_1.get('similitud', 0.0))
        sim_2 = float(top_2.get('similitud', 0.0))
        margen = sim_1 - sim_2

        if titulo_1.startswith('POL-03') and (titulo_2.startswith('POL-01') or titulo_2.startswith('POL-02')) and margen < margen_max:
            reordenado = [top_2, top_1] + utiles[2:]
            return reordenado, True, politica_original
        return utiles, False, politica_original






        
        