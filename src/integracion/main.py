#from regex import r
from src.integracion.integrador_alertas import IntegradorAlertasFraude, ClasificadorAlertasHF
from src.rag.base_conocimiento_rag import KnowledgeBaseRAG
from src.llm.gemini_client import GeminiLLMClient
from pathlib import Path
from dotenv import load_dotenv
from src.agente.agente_fraude import AgenteFraude
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import json
import time
import re



load_dotenv()

DATASET_ALERTAS = [
    # --- FRAUDES URGENTES ESPERADOS COMO CRÍTICO (30 casos) ---
    ("ALT-001", "Me robaron el celular y estan sacando plata de mi cuenta ya!", 0.20, "CRÍTICO"),
    ("ALT-002", "No autorice esta transferencia por 3 millones, bloqueen mi tarjeta urgente", 0.15, "CRÍTICO"),
    ("ALT-003", "Ayuda por favor estan haciendo compras en el exterior sin mi permiso", 0.85, "CRÍTICO"),
    ("ALT-004", "Me llego una notificacion de retiro en cajero que yo no hice", 0.45, "CRÍTICO"),
    ("ALT-005", "no reconosco ese pago urgente porfa congelen la cuenta", 0.30, "CRÍTICO"),
    ("ALT-006", "Alguien entro a mi banca en linea y cambio cosas, auxilio", 0.90, "CRÍTICO"),
    ("ALT-007", "Estan vaciando mi cuenta de ahorros en este momento!!", 0.50, "CRÍTICO"),
    ("ALT-008", "Hicieron una compra en linea que yo jamas autorice, urgente", 0.12, "CRÍTICO"),
    ("ALT-009", "Me clonaron la tarjeta, ayudenme rapido por favor", 0.72, "CRÍTICO"),
    ("ALT-010", "Me acaban de vaciar la nequi/cuenta y yo no he hecho nada", 0.25, "CRÍTICO"),
    ("ALT-011", "Bloqueen todo ya, me hackearon el correo y la app del banco", 0.35, "CRÍTICO"),
    ("ALT-012", "Estan haciendo avances en efectivo con mi tarjeta sin que yo este ahi", 0.88, "CRÍTICO"),
    ("ALT-013", "Socorro me estan transfiriendo toda la plata de mi cuenta ahorita mismo", 0.18, "CRÍTICO"),
    ("ALT-014", "No estoy en Bogota y me llego alerta de compra presencial aqui", 0.68, "CRÍTICO"),
    ("ALT-015", "Me robaron la tarjeta hace 10 minutos y ya figura un consumo", 0.40, "CRÍTICO"),
    ("ALT-016", "Cambiaron mi clave sin mi autorizacion, bloqueen el acceso ya", 0.22, "CRÍTICO"),
    ("ALT-017", "Estan pasando cobros seguidos en dolares y yo no compre nada", 0.92, "CRÍTICO"),
    ("ALT-018", "Por favor congelen mi cuenta, perdi el chip y me llegan codigos", 0.33, "CRÍTICO"),
    ("ALT-019", "Me hicieron un retiro que yo no autorice, ayudenme urgente", 0.19, "CRÍTICO"),
    ("ALT-020", "Hay compras en una tienda virtual que jamas hice, bloqueen la tarjeta", 0.55, "CRÍTICO"),
    ("ALT-021", "Alguien esta usando mi tarjeta de credito en este instante, auxilio", 0.81, "CRÍTICO"),
    ("ALT-022", "No reconosco esta salida de dinero tan grande, bloqueen urgente", 0.77, "CRÍTICO"),
    ("ALT-023", "Me llego mensaje de transferencia exitosa por 5 millones y yo no fui", 0.48, "CRÍTICO"),
    ("ALT-024", "Estan sacando dinero de mi cuenta desde otro dispositivo ya", 0.62, "CRÍTICO"),
    ("ALT-025", "Fraude en mi cuenta, por favor bloqueen todo de inmediato", 0.14, "CRÍTICO"),
    ("ALT-026", "Me robaron la billetera y ya estan intentando usar la tarjeta", 0.53, "CRÍTICO"),
    ("ALT-027", "Hicieron una compra internacional enorme sin mi permiso, ayuda", 0.86, "CRÍTICO"),
    ("ALT-028", "No fui yo quien hizo ese pago, por favor bloqueen mi producto ya", 0.28, "CRÍTICO"),
    ("ALT-029", "Estan haciendo movimientos rarisimos en mi cuenta ahorita, auxilio", 0.74, "CRÍTICO"),
    ("ALT-030", "Me suplantaron o entraron a mi cuenta, congelen todo urgente", 0.39, "CRÍTICO"),

    # --- CASOS AMBIGUOS / DUDAS / COBROS RAROS ESPERADOS COMO REVISAR (30 casos) ---
    ("ALT-031", "Perdi la billetera con mis tarjetas y veo movimientos raros", 0.65, "REVISAR"),
    ("ALT-032", "Me aparece un cobro dos veces en el mismo comercio, no se si es error", 0.25, "REVISAR"),
    ("ALT-033", "Hice un pago grande hoy y no me acuerdo bien el valor exacto", 0.60, "REVISAR"),
    ("ALT-034", "Veo un movimiento que no me suena mucho, podrian verificar?", 0.48, "REVISAR"),
    ("ALT-035", "Me descontaron mas de lo que esperaba en esa compra", 0.52, "REVISAR"),
    ("ALT-036", "No estoy seguro si este debito lo autorizo mi pareja", 0.42, "REVISAR"),
    ("ALT-037", "Por que me sale este cargo retenido si no he terminado de pagar?", 0.58, "REVISAR"),
    ("ALT-038", "Intente pagar y fallo pero igual me figura un movimiento", 0.22, "REVISAR"),
    ("ALT-039", "Hay un nombre raro en el extracto que no identifico de una", 0.66, "REVISAR"),
    ("ALT-040", "me cobraron comision y pense que este plan no tenia", 0.18, "REVISAR"),
    ("ALT-041", "Queriarevisar el estao de mi última compra", 0.55, "REVISAR"),
    ("ALT-042", "Ya pague la factura pero aun no se refleja el abono", 0.44, "REVISAR"),
    ("ALT-043", "Me salio un cobro en un comercio que no recuerdo bien", 0.51, "REVISAR"),
    ("ALT-044", "Hice una compra en cuotas y me aparece el valor total retenido", 0.47, "REVISAR"),
    ("ALT-045", "No se si este debito automatico es de una suscripcion vieja", 0.31, "REVISAR"),
    ("ALT-046", "Me figura una transaccion pendiente de ayer que no reconozco del todo", 0.57, "REVISAR"),
    ("ALT-047", "Por que me cobraron dos veces el servicio este mes?", 0.29, "REVISAR"),
    ("ALT-048", "Veo una transferencia saliente pero no se si la hice yo o mi hermano", 0.54, "REVISAR"),
    ("ALT-049", "Me llego correo de compra aprobada pero el monto me parece raro", 0.63, "REVISAR"),
    ("ALT-050", "El comercio dice que rechazo el pago pero en el banco sale descontado", 0.37, "REVISAR"),
    ("ALT-051", "Tengo un movimiento con un nombre en ingles que no ubico", 0.49, "REVISAR"),
    ("ALT-052", "Hice un retiro ayer y hoy me aparece otro parecido, es normal?", 0.61, "REVISAR"),
    ("ALT-053", "Me cobraron un valor diferente al que marcaba el datáfono", 0.34, "REVISAR"),
    ("ALT-054", "No estoy seguro si este cobro corresponde al seguro de la tarjeta", 0.21, "REVISAR"),
    ("ALT-055", "Me aparece un movimiento en una hora en que estaba durmiendo", 0.69, "REVISAR"),
    ("ALT-056", "Pague con PSE y se cerro la pagina, quiero verificar si paso", 0.41, "REVISAR"),
    ("ALT-057", "Veo un ajuste en el saldo y no entiendo de que se trata", 0.46, "REVISAR"),
    ("ALT-058", "Me llego alerta de compra por un valor menor al que suelo gastar", 0.36, "REVISAR"),
    ("ALT-059", "No reconozco bien este concepto en el historial de hoy", 0.53, "REVISAR"),
    ("ALT-060", "Me hicieron un cargo pero no me llego comprobante de la tienda", 0.27, "REVISAR"),

    # --- CONSULTAS RUTINARIAS / COTIDIANAS ESPERADAS COMO BAJO (30 casos) ---
    ("ALT-061", "Solo revisaba mi extracto mensual, gracias", 0.10, "BAJO"),
    ("ALT-062", "Cual es la fecha limite de pago de mi tarjeta este mes?", 0.08, "BAJO"),
    ("ALT-063", "Necesito descargar el certificado bancario para un tramite", 0.14, "BAJO"),
    ("ALT-064", "Hola buenas tardes, cual es mi saldo disponible actual?", 0.38, "BAJO"),
    ("ALT-065", "Quiero actualizar mi correo electronico de notificaciones", 0.19, "BAJO"),
    ("ALT-066", "nececito saber el horario de atencion de la oficina", 0.05, "BAJO"),
    ("ALT-067", "Puedo programar una transferencia recurrente para fin de mes?", 0.29, "BAJO"),
    ("ALT-068", "Donde consulto los puntos acumulados por compras?", 0.11, "BAJO"),
    ("ALT-069", "solicito copia del extracto de enero porfavor", 0.16, "BAJO"),
    ("ALT-070", "Gracias por la ayuda de ayer, todo quedo claro", 0.07, "BAJO"),
    ("ALT-071", "Como puedo activar las compras por internet en mi tarjeta?", 0.12, "BAJO"),
    ("ALT-072", "Cual es la tasa de interes actual de la cuenta de ahorros?", 0.06, "BAJO"),
    ("ALT-073", "Quiero saber cuanto me falta para completar el pago minimo", 0.24, "BAJO"),
    ("ALT-074", "Donde puedo pedir una tarjeta debito de reemplazo?", 0.17, "BAJO"),
    ("ALT-075", "Me pueden enviar el paz y salvo de mi credito anterior?", 0.09, "BAJO"),
    ("ALT-076", "Como cambio la clave de mi cajero automatico?", 0.21, "BAJO"),
    ("ALT-077", "A que hora se acreditan normalmente las transferencias interbancarias?", 0.15, "BAJO"),
    ("ALT-078", "Quiero consultar el historial de pagos de los ultimos tres meses", 0.13, "BAJO"),
    ("ALT-079", "Cual es el limite diario para transferir desde la app?", 0.26, "BAJO"),
    ("ALT-080", "Necesito ayuda para descargar el resumen tributario anual", 0.04, "BAJO"),
    ("ALT-081", "Puedo pagar mi tarjeta de credito desde otra cuenta del banco?", 0.18, "BAJO"),
    ("ALT-082", "Donde quedan los cajeros mas cercanos al centro comercial?", 0.05, "BAJO"),
    ("ALT-083", "Quiero saber si mi cuenta tiene cuota de manejo este año", 0.20, "BAJO"),
    ("ALT-084", "Como puedo ver el numero de mi cuenta completo en la app?", 0.11, "BAJO"),
    ("ALT-085", "Solicito informacion sobre los beneficios de fidelizacion", 0.08, "BAJO"),
    ("ALT-086", "Ya quedo listo el registro de mi cuenta inscrita, gracias", 0.10, "BAJO"),
    ("ALT-087", "Cual es el correo oficial para enviar soportes de un tramite?", 0.06, "BAJO"),
    ("ALT-088", "Quiero consultar el estado de mi solicitud de producto", 0.23, "BAJO"),
    ("ALT-089", "Como puedo configurar alertas de saldo en mi celular?", 0.14, "BAJO"),
    ("ALT-090", "Buenos dias, solo queria validar que mi app funcione bien", 0.09, "BAJO"),
]

registro_auditoria: list = []
umbral_accion_politica: float = 0.65
top_k_rag: int = 2

def evaluar_dataset(df: pd.DataFrame, integrador: IntegradorAlertasFraude, nombre: str) -> pd.DataFrame:
    filas = [
        integrador.evaluar_alerta(r.id_alerta, r.mensaje, r.score_transaccion) | 
        {
            'prioridad_esperada' : r.prioridad_esperada
        } for r in df.itertuples(index = False)
    ]
    res =  pd.DataFrame(filas)
    fraudes_esperados = res[res['prioridad_esperada'] == 'CRÍTICO']
    fraudes_no_bloqueados = fraudes_esperados[fraudes_esperados['prioridad_final'] != 'CRÍTICO' ]
    bajos_esperados = res[res['prioridad_esperada'] == 'BAJO']
    bajos_a_criticos = bajos_esperados[bajos_esperados['prioridad_final'] == 'CRÍTICO']

    print(f'\n=== {nombre} (n = {len(res)}) ===')
    print('Distribución prioridad final:')
    print(res['prioridad_final'].value_counts().to_dict())
    print(
        f'fraudes esperadops bloqueados (CRÍTICO): '
        f'{len(fraudes_esperados) - len(fraudes_no_bloqueados)} / {len(fraudes_esperados)}'
    )
    print(f'Fraudes NO bloqueados a CRÍTICO: {len(fraudes_no_bloqueados)}')
    if not fraudes_no_bloqueados.empty:
        print(fraudes_no_bloqueados[
            ['id_alerta', 
             'mensaje', 
             'score_transaccion', 
             'categoria_nlp', 
             'confianza_nlp', 
             'prioridad_final']
             ])
    
    print(f'Consultas BAJO enviadas a CRÍTICO: {len(bajos_a_criticos )} / {len(bajos_esperados)}')
    if not bajos_a_criticos.empty:
        print(bajos_a_criticos[
            ['id_alerta', 
             'mensaje', 
             'score_transaccion', 
             'categoria_nlp', 
             'confianza_nlp', 
             'prioridad_final']
             ])

    return res

def evaluar_revisar(res_df: pd.DataFrame, nombre: str, umbral_revisar: float = 0.50) -> None:
    revisar = res_df[res_df['prioridad_final'] == 'REVISAR'].copy()
    revisar['motivo_revisar'] = revisar.apply(
        lambda x: (
            f'score_tx >= {umbral_revisar}'
            if x['score_transaccion'] >= umbral_revisar
            else 'nlp_urgente_bajar_conf' 
        ), axis = 1
    )

    print(f'\n--- Detalle REVISAR en {nombre} (total = {len(revisar)}) ---')
    if not revisar.empty:
        print(
            revisar[
                [
                'id_alerta',
                'mensaje',
                'score_transaccion',
                'categoria_nlp',
                'confianza_nlp',
                'prioridad_esperada',
                'motivo_revisar'
            ]].to_string(index = False)
        )


def registro_resultado(alerta: dict, res: dict) -> None:
    utiles = res.get('politicas_utiles', [])
    principal = utiles[0] if utiles else {}
    secundaria = utiles[1] if len(utiles) > 1 else {}

    sim_1 = float(principal.get('similitud', 0.0)) if principal else None
    sim_2 = float(secundaria.get('similitud', 0.0)) if secundaria else None
    margen = round(sim_1 - sim_2, 4) if (sim_1 is not None and sim_2 is not None) else None

    registro_auditoria.append(
        {
            'timestamp_utc' : datetime.now(timezone.utc).isoformat(),
            'id_alerta' : alerta.get('id_alerta'),
            'mensaje' : alerta.get('mensaje'),
            'score_transaccion' : alerta.get('score_transaccion'),
            'prioridad_final' : alerta.get('prioridad_final'),
            'top_k' : top_k_rag,
            'umbral_accion_politica' : umbral_accion_politica,
            'consulta_rag' : res.get('consulta_rag'),
            'politica_principal' : principal.get('titulo'),
            'similitud_principal' : round(sim_1, 4) if sim_1 is not None else None,
            'margen_top1_top2' : margen,
            'politicas_recuperadas' : [
                {
                    'id_chunk' : p.get('id_chunk'),
                    'titulo' : p.get('titulo'),
                    'similitud' : round(float(p.get('similitud', 0.0)), 4),
                }
                for p in utiles
            ],
            'checklist_operativo' : res.get('checklist_operativo', []),
            'analisis_llm' : res.get('analisis_llm', ''),
        }
    )


def _segundos_espera_429(exception: Exception, defecto: float = 32.0) -> float:
    msg = str(exception)
    match = re.search(r'retry in ([0-9] + (?:\.[0-9]+)?)s', msg, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 2.0
    return defecto


def ejecutar_con_reintento_429(agente: AgenteFraude, alerta: dict, max_reintentos: int = 4) -> dict:
    for intento in range(max_reintentos + 1):
        try:
            return agente.ejecutar(alerta = alerta)
        except Exception as e:
            es_reintentable = any(
                token in str(e)
                for token in ('429', 'RESOURCE_EXHAUSTED', '503', 'UNAVAILABLE')
            )
            #es_429 = '429' in str(e) or 'RESOURCE_EXHAUSTED' in str(e)
            if not es_reintentable or intento == max_reintentos:
                raise
            espera = _segundos_espera_429(e) if '429' in str(e) else min(5.0 *(2 ** intento), 35.0)
            print(f'[{alerta['id_alerta']}] reintentable -> eperando {espera:.1f}s (reintento {intento + 1} / {max_reintentos})')
            time.sleep(espera)


def ejecutar_lote_auditoria(df_lote: pd.DataFrame, agente: AgenteFraude, nombre_lote: str,
                            umbral_accion_politica: float = 0.65, top_k_rag: int = 2,
                            limite_filas: int | None = None, pausa_seg: float = 0.0) -> tuple[list[dict], pd.DataFrame]:

    lote = df_lote.head(limite_filas) if limite_filas else df_lote
    registros = []
    ruta_salida = Path(__file__).resolve().parent / f'auditoria_{nombre_lote.lower()}.json'
    ruta_salida.parent.mkdir(parents = True, exist_ok = True)
    for idx, (_, fila) in enumerate(lote.iterrows(), start = 1):
        alerta = {
                    'id_alerta' : fila['id_alerta'],
                    'mensaje' : fila['mensaje'],
                    'score_transaccion' : fila['score_transaccion'],
                    'prioridad_final' : fila.get('prioridad_esperada', 'REVISAR')
                }
        try:
           res = ejecutar_con_reintento_429(agente, alerta)
           error_llm = None
        except Exception as e:
            res = {'politicas_utiles' : [], 'checklist_operativo' : [], 'analisis_llm' : ''}
            error_llm = f'{type(e).__name__} : {e}'
            print(f'f[ERROR] {alerta['id_alerta']} -> {error_llm}')

        utiles = res.get('politicas_utiles', [])
        politicas_reg_original = res.get('politica_rag_original')
        desempate_aplicado = res.get('desempate_aplicado', False)
        principal = utiles[0] if utiles else {}
        secundaria = utiles[1] if len(utiles) > 1 else {}

        sim_1 = float(principal.get('similitud', 0.0)) if principal else None
        sim_2 = float(secundaria.get('similitud', 0.0)) if secundaria else None
        margen = round(sim_1 - sim_2, 4) if (sim_1 is not None and sim_2 is not None) else None

        registros.append(
            {
                'lote' : nombre_lote,
                'id_alerta' : alerta['id_alerta'],
                'mensaje' : alerta['mensaje'],
                'score_transaccion' : alerta['score_transaccion'],
                'prioridad_final' : alerta['prioridad_final'],
                'top_k' : top_k_rag,
                'umbral_accion_politica' : umbral_accion_politica,
                'politica_principal' : principal.get('titulo'),
                'similitud_principal' : round(sim_1, 4) if sim_1 is not None else None,
                'margen_top1_top2' : margen,
                'checklist_operativo' : res.get('checklist_operativo', []),
                'analisis_llm' : res.get('analisis_llm', ''),
                'error_llm' : error_llm,
                'politica_rag_original' : politicas_reg_original,
                'desempate_aplicado' : desempate_aplicado,
            }
        )

        #Guardado parcial cada 5 alertas para no perder avances
        if idx % 5 == 0:
            ruta_salida.write_text(json.dumps(registros, ensure_ascii = False, indent = 2), encoding = 'utf-8')
        if pausa_seg > 0 and idx < len(lote):
            time.sleep(pausa_seg)

    ruta_salida.write_text(json.dumps(registros, ensure_ascii = False, indent = 2), encoding = 'utf-8')

    df_res = pd.DataFrame(
        [
            {
                'id_alerta' : r['id_alerta'],
                'prioridad' : r['prioridad_final'],
                'politica_principal' : r['politica_principal'],
                'similitud' : r['similitud_principal'],
                'margen_top1_top2' : r['margen_top1_top2'],
                'acciones_checklist' : len(r['checklist_operativo']),
                'error_llm' : r['error_llm']
            }
            for r in registros
        ]
    )
    return registros, df_res


def resumen_metricas_lote(df_res: pd.DataFrame, umbral: float = 0.65) -> dict:
    sim = df_res['similitud'].dropna()
    margen = df_res['margen_top1_top2'].dropna()
    return {
        'total_alertas' : len(df_res),
        'pct_sobre_umbral' : round((sim >= umbral).mean() * 100, 1) if len(sim) else 0.0,
        'pct_zona_gris_058_065' : round(sim.between(0.58, 0.65, inclusive = "both").mean() * 100, 1) if len(sim) else 0.0,
        'empates_estrechos_lt_003' : int((margen < 0.03).sum()),
        'con_accion_especifica' : int((df_res['acciones_checklist'] > 1).sum())
    }


if __name__ ==  '__main__':

    registros_test = []
    CORRER_PRUEBAS_MANUALES = False
    CORRER_LOTE_TEST = False
    PAUSAS_ENTRE_LLAMADAS_SEG = 5.5 # ~13 req/min para respetar el límite de 15 RPM del Free Tier

    df = pd.DataFrame(DATASET_ALERTAS, 
                      columns = ['id_alerta', 'mensaje', 'score_transaccion', 'prioridad_esperada']
        )
    # 70% exploración / 30% prueba final (estratificado por prioridad_esperada)
    df_test = df.groupby('prioridad_esperada', group_keys = False).sample(frac = 0.3, random_state = 42)
    df_expl = df.drop(df_test.index)

    clasificador = ClasificadorAlertasHF(umbral_urgencia = 0.6)
    integrador = IntegradorAlertasFraude(
        clasificador_nlp = clasificador, umbral_tx_critico = 0.8,
        umbral_tx_revision = 0.5
    )
    res_expl = evaluar_dataset(df_expl, integrador, 'CONJUNTO_EXPLORACIÓN')
    res_test = evaluar_dataset(df_test, integrador, 'CONJUNTO PRUEBA')
    evaluar_revisar(res_expl, 'CONJUNTO_EXPLORACIÓN', 0.5)
    evaluar_revisar(res_test, 'CONJUNTO PRUEBA', 0.5)

    ruta_politicas = Path(__file__).resolve().parents[2] / 'data' / 'politicas_antifraude.md'
    #texto_politicas = ruta_politicas.read_text(encoding = 'utf-8')
    rag = KnowledgeBaseRAG(ruta_politicas.read_text(encoding = 'utf-8'))
    llm = GeminiLLMClient('gemini-3.5-flash-lite')
    agente = AgenteFraude(rag, llm, 0.16, 2)
    
    # Simulamos una alerta ya evaluada por tu IntegradorAlertasFraude (Aula 4)
    if CORRER_PRUEBAS_MANUALES:
        alertas_pruebas = [
            {
                'id_alerta' : 'ALT-010',
                'mensaje' : 'Me acaban de vaciar la nequi/cuenta y yo no he hecho nada',
                'score_transaccion' : 0.25,
                'prioridad_final' : 'CRÍTICO'
            },

            {
                'id_alerta' : 'ALT-019',
                'mensaje' : 'Me hicieron un retiro que yo no autorice, ayudenme urgente',
                'score_transaccion' : 0.19,
                'prioridad_final' : 'CRÍTICO'
            },

            {
                'id_alerta' :'ALT-048',
                'mensaje' : 'Veo una transferencia saliente pero no se si la hice yo o mi hermano',
                'score_transaccion' : 0.54,
                'prioridad_final': 'REVISAR'
            },

            {
                'id_alerta' :'ALT-055',
                'mensaje' : 'Me aparece un movimiento en una hora en que estaba durmiendo',
                'score_transaccion' : 0.69,
                'prioridad_final': 'REVISAR'
            },

            {
                'id_alerta' : "ALT-089", 
                'mensaje' : "Como puedo configurar alertas de saldo en mi celular?", 
                'score_transaccion' : 0.14, 
                'prioridad_final': "BAJO"
            }
        ]

        for alerta in alertas_pruebas:
            resultado = agente.ejecutar(alerta)
            registro_resultado(alerta, resultado)

            print(f'\n\nConsulta RAG: {resultado['consulta_rag']}')
            print('\nPolíticas útiles y similitud:')
            for p in resultado['politicas_utiles']:
                print(f'    -[fp{p['id_chunk']}] {p['titulo']} -> similitud = {p['similitud']}')
            print(f'\nChecklist operativa: {resultado['checklist_operativo']}')
            print(f'\nAnálisis del agente: \n{resultado['analisis_llm']}')
            time.sleep(PAUSAS_ENTRE_LLAMADAS_SEG)

        ruta_auditoria = Path(__file__).resolve().parent / 'auditoría_alertas.json'
        ruta_auditoria.parent.mkdir(parents = True, exist_ok = True)
        ruta_auditoria.write_text(
            json.dumps(registro_auditoria, ensure_ascii = False, indent = 2),
            encoding = 'utf-8'
        )

    if CORRER_LOTE_TEST:
        registros_test, df_test_res = ejecutar_lote_auditoria(
            df_lote = df_test,
            agente = agente,
            nombre_lote = 'TEST',
            umbral_accion_politica = 0.65,
            top_k_rag = 2,
            limite_filas = 5,
            pausa_seg = PAUSAS_ENTRE_LLAMADAS_SEG
        )
        metricas_test = resumen_metricas_lote(df_res = df_test_res, umbral = 0.65)
        print('\n === MÉTRICAS LOTE TEST ===')
        print(metricas_test)
        print(df_test_res.to_string(index = False))

    registros_todos = registro_auditoria + registros_test
    if registros_todos:
        ruta_resumen = Path(__file__).resolve().parent / 'auditoria_resumen_general.json'
        ruta_resumen.write_text(
            json.dumps(registros_todos, ensure_ascii = False, indent = 2),
            encoding = 'utf-8'
        )
        
        df_auditoria = pd.DataFrame(
            [
                {
                    'lote' : r.get('lote', 'MANUAL'),
                    'id_alerta' : r.get('id_alerta'),
                    'prioridad' : r.get('prioridad_final'),
                    'score' : r.get('score_transaccion'),
                    'politica_principal' : r.get('politica_principal'),
                    'similitud' : r.get('similitud_principal'),
                    'margen_top1_top2' : r.get('margen_top1_top2'),
                    'acciones_checklist' : len(r.get('checklist_operativo', [])),
                }
                for r in registros_todos
            ])
        print("\n=== RESUMEN AUDITORÍA ===")
        print(df_auditoria.to_string(index = False))
    else:
        print("\n=== RESUMEN AUDITORÍA ===\nSin registros en esta ejecución.")