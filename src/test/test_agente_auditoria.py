from src.agente.agente_fraude import AgenteFraude

class _DummyRAG:
    def buscar_politicas(self, consulta, top_k) -> list:
        return []

class _DummyLLM:
    def analizar_alertas_con_RAG(self, alertas, politicas) -> str:
        return 'ok'

def _agente() -> AgenteFraude:
    return AgenteFraude(rag = _DummyRAG(), llm_cliente = _DummyLLM())

def test_desempate_critico_promueve_pol01_sin_tercero():
    agente = _agente()
    alerta = {'prioridad_final' : 'CRÍTICO', 'mensaje' : 'Intrusión en banca en limea'}
    utiles = [
        {'titulo' : 'POL-03: Familiar', 'similitud' : 0.658},
        {'titulo' : 'POL-01: Emergencia', 'similitud' : 0.642}
    ]
    reordenado, aplicado, original = agente.aplicar_desempate_critico(alerta = alerta, 
                                                                      utiles = utiles,
                                                                      margen_max = 0.03)
    assert aplicado is True
    assert original == 'POL-03: Familiar'
    assert reordenado[0]['titulo'].startswith('POL-01')

def test_desempate_critico_respeta_mencion_tercero():
    agente = _agente()
    alerta = {'prioridad_final' :  'CRÍTICO', 'mensaje': 'Tal vez fue mi hermano'}
    utiles =[
        {'titulo' : 'POL-03: Familiar', 'similitud' : 0.658},
        {'titulo' : 'POL-01: Emergencia', 'similitud': 0.642}
    ]
    reordenado, aplicado, _ = agente.aplicar_desempate_critico(alerta = alerta, utiles = utiles,
                                                               margen_max = 0.03)
    assert aplicado is False
    assert reordenado[0]['titulo'].startswith('POL-03')

def tesr_desempate_no_aplica_fuera_de_critico():
    agente = _agente()
    alerta = {'prioridad_final' : 'REVISAR', 'mensaje' : 'Movimiento raro'}
    utiles = [
        {'titulo' : 'POL-03: Familiar', 'similitud' : 0.658},
        {'titulo' : 'POL-01: Emergencia', 'similitud' : 0.642}
    ]
    reordenado, aplicado, _ = agente.aplicar_desempate_critico(alerta, utiles, 0.03)
    assert aplicado is False
    assert reordenado[0]['titulo'].starswith('POL-03')

def test_esquema_minimo_registro_auditoria():
    registro = {
        'lote' : 'TEST',
        'id_alerta' : 'ALT-006',
        'prioridad_final' : 'CRÍTICO',
        'politica_principal' : 'POL-01: Emergencia y fraude confirmado (CRÍTICO)',
        'politica_rag_original' : 'POL-03: Posible transacción realizada por familiar o tercero conocido',
        'desempate_aplicado':  True,
        'error_llm' : None
    }

    claves = {
        'lote',
        'id_alerta',
        'prioridad_final',
        'politica_principal',
        'politica_rag_original',
        'desempate_aplicado',
        'error_llm',
    }
    assert claves.issubset(registro.keys())


