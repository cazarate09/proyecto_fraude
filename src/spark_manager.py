"""
Este archivo se crea y se usará para controlar el iniciio de sesión en PySpark
evitando que se abran múltiples sesiones, aplicando el patrón Singleton 
"""
import os
import sys
from pyspark.sql import SparkSession

class SparkManager:
    """
    Clase orientada a objetos para gestionar la SparkSession y el procesamiento
    distribuido de Big Data para detección de fraude.
    """
    def __init__(self, app_name: str = 'FraudeDetectionBigData', local_dir: str = r'D:\Especialización IA\Proyecto fraude IA\spark_tmp'):
        self.app_name = app_name
        self.local_dir = local_dir
        self.spark = None

    def iniciar_sesion(self) -> SparkSession:
        """Inicia y retorna una sesión de Spark optimizada para ejecución local."""
        print('[SPARK] Inicializando SparkSession...')
        os.environ['SPARK_SUBMIT_OPTS'] = "--add-opens=java.base/sun.security.action=ALL-UNNAMED --add-opens=java.base/java.lang=ALL-UNNAMED --add-opens=java.base/java.invoke=ALL-UNNAMED --add-opens=java.base/java.lang.reflect=ALL-UNNAMED --add-opens=java.base/java.io=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED --add-opens=java.base/javax.security.auth=ALL-UNNAMED"
        self.spark = SparkSession.builder\
            .appName(self.app_name) \
            .master('local[*]') \
            .config('spark.driver.memory', '4g') \
            .config('spark.sql.warehouse.dir', 'file:///C:/temp')\
            .config('spark.driver.host', '127.0.0.1') \
            .config('spark.hadoop.fs.defaultFS', 'file:///') \
            .getOrCreate()
        # Silenciamos los logs excesivos de advertencias en la terminal
        self.spark.sparkContext.setLogLevel('ERROR')
        print('[SPARK] ¡Sesión de Spark creada con éxito!')
        return self.spark

    def cerrar_sesion(self) -> None:
        """Cierra la sesión de Spark de forma segura."""
        if self.spark:
            self.spark.stop()
            print('[SPARK] Sesión de spark finalizada.')
