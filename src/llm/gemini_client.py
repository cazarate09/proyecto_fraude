import os
from google import genai
from google.genai import types

class GeminiLLMClient:
    """
    Cliente reutilizable para consultar Gemini y sintetizar análisis de alertas
    de fraude respaldados por políticas recuperadas vía RAG.
    """
    def __init__(self, model_name: str, api_key: str | None = None):
        clave = api_key or os.getenv('GEMINI_API_KEY')
        if not clave:
            raise ValueError('Falta el GEMINI_API_KEY. Se debe configurar en el entorno o pasarla al constructor.')
        self.cliente = genai.Client(api_key = clave)
        self.model_name = model_name

    def generar_respuesta(self, promp: str, instruccion_sistema: str, temperatura: float = 0.2) -> str:
        config = types.GenerateContentConfig(
            temperature = temperatura,
            system_instruction = instruccion_sistema
        )
        respuesta = self.cliente.models.generate_content(
            model = self.model_name,
            contents = promp,
            config = config

        )
        return (respuesta.text or "").strip()

    def analizar_alertas_con_rag(self, alerta: dict, politicas: list[dict]) -> str:
        instruccion = (
            "Eres un asistente de apoyo para analistas de prevención de fraude. "
            "Responde en español de forma breve, clara y estructurada. "
            "Usa EXCLUSIVAMENTE la información de las políticas proporcionadas; "
            "si algo no está en las políticas, dilo explícitamente sin inventar reglas ni plazos."
        )

        if politicas:
            contexto_politicas = '\n\n'.join(
                f'[fp{p['id_chunk']}] {p['titulo']}:\n{p['contenido']}'
                for p in politicas
            )
        else:
            contexto_politicas = 'No se recuperaron políticas relevantes.'

        promt = f"""
Alerta evaluada:
- ID: {alerta.get('id_alerta', 'N/A')}
- Prioridad final: {alerta.get('prioridad_final', 'N/A')}
- Score transacción: {alerta.get('score_transaccion', 'N/A')}
- Manejo del cliente: {alerta.get('mensaje', 'N/A')}

Po+iticas recuperadas por RAG:
{contexto_politicas}

Entrega exactamente tres secciones:
1. **Resumen del caso:** qué reporta el cliente y cuáñ es su prioridad/riesgo actual.
2. **Política aplicable:** cuál política encaja y qué indica el texto.
3. **Verificaciones sugeridas:** qué debe revisar o confirmar el analista según la política.
""".strip()

        return self.generar_respuesta(
            promp = promt,
            instruccion_sistema = instruccion,
            temperatura = 0.2            
        )
