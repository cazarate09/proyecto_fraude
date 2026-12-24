import pandas as pd
from abc import ABC, abstractmethod

class BasePipeLine(ABC):
    """
    Clase base abstracta que define el contrato obligatorio 
    para cualquier etapa de nuestro pipeline de datos.
    """
    @abstractmethod
    def ejecutar(self, datos: pd.DataFrame) -> pd.DataFrame:
        """
        Toda etapa futura DEBE implementar este método, 
        o Python lanzará un TypeError.
        """
        print(f'[LOG] Procesando etapa en el pipeleine de transacciones...')
        return datos
# ==========================================
# 2. IMPLEMENTACIÓN DE LA ETAPA 1: LIMPIEZA
# ==========================================
class LimpiezaDeDatos(BasePipeLine):
    def ejecutar(self, datos: pd.DataFrame) -> pd.DataFrame:
        print('[1/2] Ejecutando limpieza de transacciones...')
        #Eliminación de dupicados y rellenado de NULOS básicos
        datos_limpios = datos.drop_duplicates().fillna(
            {
                'monto': 0.0,
                'dispositivo_conocido': True
            })
        return datos_limpios

# ==========================================
# 3. IMPLEMENTACIÓN DE LA ETAPA 2: REGLAS DE FRAUDE
# ==========================================
class DeteccionFraudeReglas(BasePipeLine):
    """
    def ejecutar(self, datos: pd.DataFrame) -> pd.DataFrame:
        print('[2/2] Aplicando reglas iniciales de detección de fraudes...')
        #Marcar como potencial fraude si el monto es mayor a 10.000
        datos['es_fraude_potencial'] = datos['monto'] > 10000.0
        return datos
    """
    def ejecutar(self, datos: pd.DataFrame) -> pd.DataFrame:
        datos_base = super().ejecutar(datos)
        print('[2/2] Aplicando reglas iniciales de ejecución de fraudes...')
        #Marcar como potencial fraude si el monto es mayor a 10.000
        datos_base['es_fraude_potencial'] = datos_base['monto'] > 10000.0
        return datos_base
    

    


