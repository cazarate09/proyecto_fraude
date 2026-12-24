from pyspark.sql import SparkSession, DataFrame

class SparkLoader:
    """
    Clase para cargar y procesar masivamente los datos de fraude utilizando PySpark.
    """
    def __init__(self, spark_session: SparkSession, file_path: str):
        self.spark = spark_session
        self.file_path = file_path
        self.df_spark: DataFrame = None

    def cargar_datos(self) -> DataFrame:
        """Lee el archivo CSV masivo utilizando inferencia de esquemas de Spark."""
        print('[SPARK ETL] Cargando datos desde: {self.file_path} ')
        self.df_spark = self.spark.read \
            .option('header', 'true') \
            .option('inferSchema', 'True') \
            .csv(self.file_path)
        print(f'[SPARK ELT] Datos cargados con éxito! Total de particiones {self.df_spark.rdd.getNumPartitions()}')
        return self.df_spark

    def mostrar_esquema_y_muestra(self, numero: int = 5) -> None:
        """Muestra la estructura de las columnas y las primeras filas del DataFrame distribuido."""
        print('\n[SPARK ETL] Esquema del Dataframe:')
        self.df_spark.printSchema()
        print(f'\n[SPARK ETL] Primeras {numero} filas del dataset:')
        self.df_spark.show(numero, truncate = False)

