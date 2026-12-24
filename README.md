# Sistema de Auditoría y Análisis de Fraude con RAG

Módulo de orquestación y auditoría para alertas de fraude que combina recuperación de políticas (RAG), reglas deterministas de desempate y análisis con LLM.

## Parámetros finales
- **Recuperación RAG:** `top_k = 2`
- **Umbral de acción por política:** `umbral_accion_politica = 0.65`
- **Margen de desempate crítico:** `margen_desempate = 0.03`
- **Resiliencia:** reintentos con *backoff* exponencial para errores `429` (`RESOURCE_EXHAUSTED`) y `503` (`UNAVAILABLE`), pausas entre llamadas y guardado parcial durante la ejecución por lotes.

## Resultados de validación (`df_test`, `n = 27`)
- **Estabilidad:** `27/27` alertas procesadas sin errores (`error_llm: null`, incluido `ALT-051` tras reintento).
- **Cobertura sobre umbral (`>= 0.65`):** `66.7%` (`9/27`).
- **Zona gris (`0.58–0.65`):** `29.6%` (`15/27`).
- **Desempate crítico aplicado:** `3` casos (`ALT-006`, `ALT-014` y `ALT-027`), reordenados de `POL-03` hacia `POL-01`/`POL-02` con trazabilidad en `politica_rag_original` y `desempate_aplicado`.

## Limitaciones conocidas
- **Ruido semántico en `BAJO`:** algunas consultas operativas (`ALT-078`, `ALT-084`) recuperan `POL-03` como política principal.
- **Brechas de cobertura en `REVISAR`:** casos como `ALT-035`, `ALT-056`, `ALT-041`, `ALT-060` y `ALT-057` mapean a POL-05 con similitudes de 0.646–0.698 (antes el LLM reportaba huecos de política).

## Notas de operación y entrega
- Mantener los flags de ejecución de lotes apagados (o con límite de filas) en `src/integracion/main.py` para evitar consumo accidental de cuota.
- Los artefactos `auditoria_test.json` y `auditoria_resumen_general.json` contienen los mismos 27 registros del lote `TEST`.