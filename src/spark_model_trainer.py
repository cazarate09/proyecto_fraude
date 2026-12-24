from pyspark.sql import DataFrame
from pyspark.ml.classification import RandomForestClassifier, RandomForestClassificationModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql import functions as F
from pyspark.sql.functions import col

class SparkModelTrainer:
    """
    Clase para entrenar y evaluar modelos distribuidos de detección de fraude
    utilizando PySpark ML.
    """
    def __init__(self, features_col: str, label_col: str):
        self.features_col = features_col
        self.label_col = label_col
        self.model: RandomForestClassificationModel = None

    def entrenar_random_forest(self, train_df: DataFrame, num_arboles: int, 
                               max_depth: int, seed: int) -> RandomForestClassificationModel:
        """Entrena un modelo Random Forest distribuido sobre train_df."""
        print(f'\n[SPARK ML TRAINING] Entrenando Random Forest (árboles = {num_arboles}, max_depth = {max_depth})...')
        rf = RandomForestClassifier(
            featuresCol = self.features_col,
            labelCol = self.label_col,
            numTrees = num_arboles,
            maxDepth = max_depth,
            seed = seed 
        )
        self.model = rf.fit(train_df)
        print('[SPARK ML TRAIN] ¡Entrenamiento completado!')
        return self.model

    def evluar_modelo(self, test_df: DataFrame) -> dict:
        if self.model is None:
            raise ValueError('Primero debe entrenar el modelo con la función "entrenar_random_forest()"')
        print('\n[SPARK ML EVALUACIÓN] Generando predicciones del conjunto de prueba...')
        predicciones = self.model.transform(test_df)
        
        eval_auc = BinaryClassificationEvaluator(
            labelCol = self.label_col,
            rawPredictionCol = 'rawPrediction',
            metricName = 'areaUnderROC'
        )
        auc_roc = eval_auc.evaluate(predicciones)

        eval_f1 = MulticlassClassificationEvaluator(
            labelCol = self.label_col,
            predictionCol = 'prediction',
            metricName = 'f1'
        )
        f1_score = eval_f1.evaluate(predicciones)

        eval_acc = MulticlassClassificationEvaluator(
            labelCol = self.label_col,
            predictionCol = 'prediction',
            metricName = 'accuracy' 
        )
        accuracy = eval_auc.evaluate(predicciones)

        metricas = {
            'auc_roc' : auc_roc,
            'f1' : f1_score,
            'accuraccy' : accuracy
        }

        print(f'[SPARK ML EVAL] Área bajo la curva (AUC) global:   {auc_roc:.4f}')
        print(f'[SPARK ML EVAL] F1-Score global:                   {f1_score:.4f}')
        print(f'[SPARK ML EVAL] Accuracy global:                   {accuracy:.4f}')
        predicciones.select(self.label_col, 'prediction', 'probability').show(10, truncate = False)
        return metricas

    def evaluar_fraude(self, test_df: DataFrame) -> dict:
        """Evalúa específicamente el comportamiento del modelo en la clase de fraude (isFraud = 1)."""
        if self.model is None:
            raise ValueError('Primero se debe entrenar el modelo con la función entrenar_random_forest().')
        print('\n[SPARK ML FRAUDE] Analizando desempeño en casos de fraude (isFraud = 1)...')
        predicciones = self.model.transform(test_df).cache()
        conteos = predicciones.groupBy(
            col(self.label_col).cast('int').alias('real'),
            col('prediction').cast('int').alias('predicho')
        ).count().collect()

        matriz = {(r['real'], r['predicho']) : r['count'] for r in conteos}
        tp = matriz.get((1, 1), 0) # Fraude real predicho como fraude
        fn = matriz.get((1, 0), 0) # Fraude real predicho como no fraude
        fp = matriz.get((0, 1), 0) # No fraude predicho como fraude
        tn = matriz.get((0, 0), 0) # No fraude predicho como No fraude
        total_fraudes_reales = tp + fn

        precision_fraude = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall_fraude = tp / total_fraudes_reales if total_fraudes_reales > 0 else 0.0
        f1_fraude = (
            2 * precision_fraude * recall_fraude / (precision_fraude + recall_fraude) 
            if (precision_fraude + recall_fraude) > 0 else 0.0
        )
        print(f' - Total fraudes reales en Test             {total_fraudes_reales:,}')
        print(f' - True Positives (Fraudes detectados):     {tp:,}')
        print(f' - False Negatives (Fraudes escapados):     {fn:,}')
        print(f' - False Positives (Falsas alarmas):        {fp:,}')
        print(f' - True Negatives (Legptimos Correctos):    {tn:,}')
        print(f' - Precisión (Clase 1): {precision_fraude:.4f}')
        print(f' - Recall (clase 1): {recall_fraude:.4f}')
        print(f' - F1-Score (Clase 1): {f1_fraude:.4f}' )

        print('\n[SPARK ML FRAUDE] Muestra de transacciones con isFraud = 1')
        predicciones.filter(col(self.label_col) == 1).select(
            self.label_col, 'prediction', 'probability'
        ).show(10, truncate = False)

        print('\n[SPARK ML FRAUDE] Casos de fraude escapados (isFraud = 1 pero con predicción = 0):')
        predicciones.filter(
            (col(self.label_col) == 1) & (col('prediction') == 0.0)
        ).select('step', 'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig',
                 'errorbalanceOrg', 'errorbalanceDest', self.label_col,
                 'prediction', 'probability'
        ).show(20, truncate = False)

        predicciones.unpersist()

        return {
            'total_fraudes_reales' : total_fraudes_reales,
            'tp' : tp,
            'fn': fn,
            'fp': fp,
            'tn': tn,
            'precision_fraude': precision_fraude,
            'recall_fraude': recall_fraude,
            'f1_fraude': f1_fraude
        }




    

        