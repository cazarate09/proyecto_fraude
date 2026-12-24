from pyspark.sql import DataFrame
from pyspark.ml.feature import VectorAssembler
from pyspark import StorageLevel

class SparkMLPreparer:
    """
    Clase para ensamblar variables (features) y dividir datos distribuidos
    en conjuntos de entrenamiento y prueba para PySpark ML.
    """
    def __init__(self, df_spark: DataFrame, label_col: str):
        self.df = df_spark
        self.label_col = label_col
        self.df_vectorizado: DataFrame = None

    def ensambler_features(self, feature_cols: list[str], output_cols: str) -> DataFrame:
        """
        Combina las columnas numéricas y codificadas en un único vector ('features').
        """
        print('\n[SPARK ML PREP] Ensamvblando vector de características...')
        existentes = [c for c in feature_cols if c in self.df.columns]
        faltantes = [c for c in feature_cols if c not in self.df.columns]
        if faltantes:
            print(f'\n[ADVERTENCIA] Columnas que no se encontraron en el dataset: {faltantes}')

        assembler = VectorAssembler(
            inputCols = existentes,
            outputCol = output_cols,
            handleInvalid = 'skip' 
        )
        self.df_vectorizado = assembler.transform(self.df)
        print(f'[SPARK ML PREP] Vector {output_cols} creado con {len(existentes)} variables {existentes}')
        return self.df_vectorizado

    def dividir_train_test(self, train_ratio: float = 0.0, seed: int = 42) -> tuple[DataFrame, DataFrame]:
        """
        Divide el DataFrame vectorizado en conjuntos de entrenamiento y prueba.
        """
        if self.df_vectorizado is None:
            raise ValueError('Se debe ejecutar primero la función ensamble_features antes de dividir en entrenamiento y test')
        test_ratio = round(1.0 - train_ratio, 2)
        print(f'\n[SPARK ML PREP] Dividiendo datos ({int(train_ratio * 100)} % train / {int(test_ratio*100)}% test)...')
        train_df, test_df = self.df_vectorizado.randomSplit([train_ratio, test_ratio], seed = seed)
        train_df = train_df.persist(StorageLevel.MEMORY_AND_DISK)
        print(f'[SPARK ML PREP] Registros en train: {train_df.count():,}')
        print(f'[SPARK ML PREP] Registros en test: {test_df.count():,}')
        return train_df, test_df
        
            

