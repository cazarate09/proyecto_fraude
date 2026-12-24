from src.pipeline_fraude import LimpiezaDeDatos, DeteccionFraudeReglas
from src.loader import CargarDatos
from src.model_trainer import FraudModelTrainer
from src.threshold_tuning import UmbralAjustador
from src.spark_manager import SparkManager
from src.spark_loader import SparkLoader
from src.spark_transformer import SparkTransformer
from src.spark_ml_prep import SparkMLPreparer
from src.spark_model_trainer import SparkModelTrainer
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 4. EJECUCIÓN Y PRUEBA DEL PIPELINE
# ==========================================
if __name__ == '__main__':
    gestor_datos = CargarDatos('PS_20174392719_1491204439457_log.csv')
    ruta_csv = gestor_datos.obtener_ruta_local()
    if ruta_csv:
        manejador = SparkManager(app_name = 'FraudDetectionDistributed')
        spark = manejador.iniciar_sesion()
        try:
            #PySpark lee masivamente el archivo desde la ruta obtenida
            #1. Cargar datos ded forma distribuída             
            loader = SparkLoader(spark, ruta_csv)
            df_spark = loader.cargar_datos()
            loader.mostrar_esquema_y_muestra(8)
            # 2. Transformación y limpieza distribuida
            transformar = SparkTransformer(df_spark)
            transformar.contar_registros()
            transformar.limpiar_nulos()
            df_limpio = transformar.crear_features_fraude()
            #Codificar campo 'type' y tomar el datset actualizado
            transformar.df = df_limpio
            df_preparado = transformar.codificar_tipo_de_transaccion('type')
            #transformar.analizar_distribucuion_fraude('isFraud')
            #transformar.estadisticas_descriptivas()
            
            #3. Ensamblaje de features y dividir en entrenamiento y prueba
            columnas_modelo = [
                "step",
                "type_idx",
                "amount",
                "oldbalanceOrg",
                "newbalanceOrig",
                "oldbalanceDest",
                "newbalanceDest",
                "errorbalanceOrg",
                "errorbalanceDest"
            ]
            ml_prep = SparkMLPreparer(df_preparado, 'isFraud')
            ml_prep.ensambler_features(feature_cols = columnas_modelo, output_cols = 'features')
            train_df, test_df = ml_prep.dividir_train_test(train_ratio = 0.8, seed = 42)
            train_df.select('features', 'isFraud').show(5, truncate = False)
            trainer = SparkModelTrainer(features_col = 'features', label_col = 'isFraud')
            trainer.entrenar_random_forest(train_df, num_arboles = 28, max_depth = 6, seed = 42)
            metricas_globales = trainer.evluar_modelo(test_df)
            metricas_fraude = trainer.evaluar_fraude(test_df)

            
            #Aplicar transformación masiva
            #df_transformado = transformar.crear_features_fraude()
            #transformar.mostrar_muestra(5)
        finally:
            #Se cierra la sesión de Spark
            manejador.cerrar_sesion()
    else:
        print('[ERROR] No se pudo procesar la ruta del archivo CSV')

    """
    manejador = SparkManager()
    manejador.iniciar_sesion()
    manejador.cerrar_sesion()
    # Creamos un pequeño DataFrame de prueba simulando transacciones bancarias
    datos_prueba = pd.DataFrame(
        {
            'id_transaccion': [1, 2, 2, 3],
            'monto': [159.50, 12000.0, 12000.0, 3500.25],
            'dispositivo_conocido': [True, False, False, True]
        }
    )
    print('---- Datos originales ----')
    print(datos_prueba)
    print('\n' + '=' * 40 + '\n')
    
    # Instanciamos nuestras etapas basadas en POO
    conexion_cargar = CargarDatos('PS_20174392719_1491204439457_log.csv')
    df = conexion_cargar.cargar_desde_API()
    try:
        if df is None:
            raise('Los datos del dataset no se cargaron correctamente')
        resumen = conexion_cargar.resumen_inicial()
        print('\n---- Resumen inicial del dataset ----')
        for key, value in resumen.items():
            print(f'{key}: {value}')
        trainer = FraudModelTrainer(df, 'isFraud')
        trainer.preparar_dotenv() if hasattr(trainer, 'preparar_dotenv') else trainer.preparar_datos()
        trainer.entrenar_modelos()
        trainer.evaluar_modelo()

        ajustador = UmbralAjustador(trainer.model, trainer.X_test, trainer.y_test)
        ajustador.buscar_mejor_umbral()

    except Exception as error:
        print(f'Proceso finalizado porque se presentó un error desconocido {error}...')
            
    #limpiador  = LimpiezaDeDatos()
    #detector = DeteccionFraudeReglas()

    # Ejecutamos el flujo paso a paso respetando el contrato abstractor
    #datos_paso_1 = limpiador.ejecutar(datos_prueba)
    #datos_finales = detector.ejecutar(datos_paso_1)

    print('\n' + '='*40 + '\n')
    print('--- Datos finales con super()')
    #print(datos_finales)
    """