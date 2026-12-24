from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

class AnalizadorAlertasNLP:
    """
    Clasificador ligero de alertas o reportes de clientes usando TF-IDF
    y Regresión Logística (sin depender de Hugging Face).
    """
    def __init__(self):
        self.modelo = Pipeline(
            [
                ('tfidf', TfidfVectorizer(lowercase= True, ngram_range = (1, 2))),
                ('clf', LogisticRegression(max_iter = 1000))
           ])
        self.entrenado = False

    def entrenar(self, texto: list[str], etiquetas: list[str]) -> None:
        self.modelo.fit(texto, etiquetas)
        self.entrenado = True

    def predecir_alertas(self, mensajes: list[str]) -> list[dict]:
        if not self.entrenado:
            raise ValueError('Primero debe ser entrenado el modelo con la función entrenar()')
        predicciones = self.modelo.predict(mensajes)
        probabilidades = self.modelo.predict_proba(mensajes)
        clases = list(self.modelo.classes_)

        resultados = []
        for mensaje, pred, probs in zip(mensajes, predicciones, probabilidades):
            confianza = max(probs)
            resultados.append(
                {
                    'mensaje' : mensaje,
                    'categoria' : str(pred),
                    'confianza' : round(float(confianza), 4),
                    'detalle_clases' : {str(c): round(float(p), 4) for c, p in zip(clases, probs) }
                }
            )
        return resultados

if __name__ == '__main__':
    # Datos de ejemplo de reportes/alertas
    textos_train = [
        # URGENTE_FRAUDE
        "Me robaron la tarjeta y hicieron un retiro que yo no autorice urgente",
        "Transferencia desconocida por un monto alto, bloqueen mi cuenta ya",
        "Fraude en mi ultima compra, no reconozco ese movimiento",
        "Estan vaciando mi cuenta ahora mismo, ayudenme a congelar la tarjeta",
        "Aparecio un cargo que yo no hice en mi cuenta de ahorros",
        "Perdi mi celular con la app abierta y veo transferencias no autorizadas",
        "Me llamaron haciendose pasar por el banco y sacaron dinero de mi cuenta",
        "Veo un pago internacional que jamas aprobe, necesito reportarlo de inmediato",
        "Clonaron mi tarjeta, hay movimientos sospechosos en este momento",
        "No reconozco este retiro en cajero, por favor intervengan urgente",
        "No autoricé esta transferencia", 
        "Transferencia no autorizada", 
        "Ayúdenme urgente",
        "Desconozco esta transferencia",

        # NORMAL
        "Hice un pago normal de servicios hoy, todo bien",
        "Consulta sobre el saldo disponible de mi cuenta de ahorros",
        "Quiero actualizar mi correo electronico en la app",
        "Solo revisaba mi extracto mensual, gracias",
        "Necesito descargar el certificado de mi cuenta para un tramite",
        "Quiero saber la fecha de corte de mi tarjeta de credito",
        "Pague la factura del internet esta manana sin inconvenientes",
        "Consulto los horarios de atencion de la sucursal mas cercana",
        "Solicito informacion sobre como activar notificaciones de compra",
        "Revise el historial de mis movimientos del mes pasado y todo coincide"
    ]

    etiquetas_train = [
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "URGENTE_FRAUDE",
        "NORMAL",
        "NORMAL",
        "NORMAL",
        "NORMAL",
        "NORMAL",
        "NORMAL",
        "NORMAL",
        "NORMAL",
        "NORMAL",
        "NORMAL"

    ]

    analizador = AnalizadorAlertasNLP()
    analizador.entrenar(textos_train, etiquetas_train)
    nuevas_alertas = [
        "No autorice esta transferencia, por favor ayudenme urgente",
        "Solo revisaba mi extracto mensual, gracias"
    ]

    for item in analizador.predecir_alertas(nuevas_alertas):
        print(item)
