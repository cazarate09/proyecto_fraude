from pyspark.sql import DataFrame
from pyspark.ml.feature import StringIndexer
import pyspark.sql.functions as F

class SparkTransformer:
    """
    Clase para transformar, explorar y limpiar el DataFrame distribuido en PySpark.
    """
    def __init__(self, df_spark: DataFrame):
        self.df = df_spark

    def contar_registros(self) -> int:
        total = self.df.count()
        print(f'[SPARK TRANSFORM] Total de registros distribuídos del dataset: {total:,}')
        return total

    def analizar_distribucuion_fraude(self, columna_objetivo: str = 'isFraud') -> None:
        """
        Calcula la distribución de la clase objetivo (fraude vs no fraude) 
        aprovechando el motor paralelo de Spark.
        """
        print(f'\n[SPARK TRANSFORM] Analizando distribucuión de la columna: {columna_objetivo}')
        if columna_objetivo in self.df.columns:
            #Agrupamos y contamos de forma distribuida
            distribucion = self.df.groupBy(columna_objetivo).count()
            distribucion.show(truncate = False)
        else:
            print(f'\n[ADVERTENCIA] La columna {columna_objetivo} no se encuentra en el dataframe')
            print(f'\nColumnas disponibles: {self.df.columns}')

    def estadisticas_descriptivas(self) -> None:
        """Muestra un resumen estadístico básico de las variables numéricas."""
        print('\n[SPARK TRANSFORM] Generando resumen estadístico distribuído...')
        self.df.describe().show()

    def crear_features_fraude(self) -> DataFrame:
        """
        Crea nuevas variables predictivas (Feature Engineering) de forma distribuida:
        - errorbalanceOrg: Diferencia entre el balance inicial, el monto y el balance final del emisor.
        - errorbalanceDest: Diferencia entre el balance inicial, el monto y el balance final del receptor.
        """
        print('\n[SPARK TRANSFORM] Aplicando ingeniería de características distribuídas...')
        self.df = self.df\
            .withColumn('errorbalanceOrg', F.expr('oldbalanceOrg - amount - newbalanceOrig'))\
            .withColumn('errorbalanceDest', F.expr('oldbalanceDest + amount - newbalanceOrig'))
        print('[SPARK TRANSFORM] Nuevas columnas de error de balance agragadas al dataset')
        return self.df

    def limpiar_nulos(self) -> DataFrame:
        """Elimina filas con valores nulos en columnas clave de forma distribuida."""
        columnas_clave = [
            'step', 'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig',
            'oldbalanceDest', 'newbalanceDest', 'isFraud'
        ]
        existentes = [c for c in columnas_clave if c in self.df.columns]
        antes = self.df.count()
        self.df = self.df.dropna(subset = existentes)
        despues = self.df.count()
        print(f'\n[SPARK TRANSFORM] Limpieza de nulos completada, se eliminaron: {antes - despues:,} filas')
        return self.df

    def codificar_tipo_de_transaccion(self, columna_tipo: str = 'type') -> DataFrame:
        """Convierte la columna categórica 'type' en un índice numérico ('type_idx')."""
        print(f'\n[SPARK TRANSFORM] Codificando columna categórica {columna_tipo}...')
        indexer = StringIndexer(inputCol = columna_tipo, outputCol = 'type_idx', handleInvalid = 'keep')
        self.df = indexer.fit(self.df).transform(self.df)
        self.df.select(columna_tipo, 'type_idx').distinct().show(truncate = False)
        return self.df

    def mostrar_muestra(self, numero_registros: int) -> None:
            """Presenta una muestra del DataFrame transformado."""
            print(f'\n[SPARK TRANSFORM] Primeros {numero_registros} registros transformados')
            cols = [c for c in ['step', 'type', 'type_idx', 'amount', 'isFraud', 'errorbalanceOrg', 'errorbalanceDest']
                    if c in self.df.columns]
            #return self.df.select('step', 'type', 'amount', 'nameOrig', 'errorbalanceOrg', 'errorbalanceDest').show(
            #    numero_registros, truncate = False)
            self.df.select(*cols).show(numero_registros, truncate = False)
    