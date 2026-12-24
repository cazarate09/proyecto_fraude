import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_recall_curve, auc

class FraudModelTrainer:
    def __init__(self, df: pd.DataFrame, target_column: str = 'isFraud'):
        self.df = df
        self.targer_column = target_column
        self.model = None
        self.X_train, self.X_test, self.y_train, self.y_test =  None, None, None, None

    def preparar_datos(self, test_size: float = 0.2, random_state: int = 42 ) -> None:
        print('[ML] Preparando características y división de los datos...')

        #Se seleccionan las variables numéricas del Dataset para el módulo inicial
        features = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
                    'oldbalanceDest', 'newbalanceDest']
        X = self.df[features]
        y = self.df[self.targer_column]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size = test_size, random_state = random_state, stratify = y  
        )
        print(f'Datos de entrenamiento: {self.X_train.shape}')
        print(f'Datos de prueba: {self.X_test.shape}')

    def entrenar_modelos(self) -> None:
        print('[ML] Entrenar modelo Random Forest usando class_wight = "balanced"')
        self.model = RandomForestClassifier(
            #n_estimators = 50,
            class_weight = 'balanced',
            random_state = 42,
            n_jobs = 1,
            #max_depth = 2)
        )
        self.model.fit(self.X_train, self.y_train)
        print('[Ml] Entrenamiento finalizado con éxito!')

    def evaluar_modelo(self) -> dict:
        if self.model is None:
            raise ValueError('El modelo no ha sido evaluado todavía')
        y_pred = self.model.predict(self.X_test)
        y_proba = self.model.predict_proba(self.X_test)[:, 1]

        #Calcular precision-recall AUC (métrica clave para desbalanceo extremo)
        precision, recall, thresholds = precision_recall_curve(self.y_test, y_proba)
        pr_auc = auc(recall, precision)
        print('\n --- Reporte Clasificación ---')
        print(classification_report(self.y_test, y_pred))
        return{'pr_auc' : pr_auc}

class FraudModelOptimizar(FraudModelTrainer):
    def buscar_mejores_parametros(self) -> dict:
        """Realizar una búesqueda rejilla GridSearchCV de los mejoers parámetros"""
        print('[ML] Iniciando optimización de hiperparámetros con GridSearchCV')
        param_grid = {
            'max_depth' : [3, 5, 7, 10],
            'n_estimators' : [50, 100, 150]
        }

        rf = RandomForestClassifier(
            class_weight = 'balanced',
            random_state = 42,
            n_jobs = 1)

        grid_search = GridSearchCV(
            estimator = rf,
            param_grid = param_grid,
            scoring = 'average_precision',
            cv = 3,
            verbose = 2        
        )

        grid_search.fit(self.X_train, self.X_train if hasattr(self, '_train') else self.y_train)

        print(f'\n[ML] ¡Mejores hiperparámetros encontrados!{grid_search.best_params_}')
        self.model = grid_search.best_estimator_
        return grid_search.best_params_



