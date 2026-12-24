import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

class UmbralAjustador:
    def __init__(self, model, X_test, y_test):
        self.model = model
        self.X_test = X_test

        #Convertir y_test en un array plano de una dimensión
        self.y_test = np.asarray(y_test).astype(int).ravel()

        # Obtenemos las probabilidades de la clase positiva y aplanamos de forma segura
        proba_raw = self.model.predict_proba(self.X_test)
        if len(proba_raw.shape) > 1  and proba_raw.shape[1] > 1:
            self.y_proba = proba_raw[:, 1].ravel()
        else:
            self.y_proba = proba_raw.ravel()

    def evaluar_umbral_personalizado(self, umbral: float) -> dict:
        y_pred_custom = (self.y_proba >= umbral).astype(int).ravel()
        precision = precision_score(self.y_test, y_pred_custom, zero_division = 0)
        recall = recall_score(self.y_test, y_pred_custom, zero_division =  0)
        f1 = f1_score(self.y_test, y_pred_custom, zero_division = 0)

        print(f' --- Umbral: {umbral} --- ')
        print(f'Precisión: {precision:.4f} | Recall: {recall:.4f} | F1-Score: {f1:.4f}\n')
        return {'umbral': umbral,
                'precision': precision, 
                'recall': recall,
                'f1': f1}

    def buscar_mejor_umbral(self, umbrales: list = [0.3, 0.5, 0.7, 0.8, 0.9]) -> None:
        print('[TUNING] Buscando el mejor umbral ed decisión')
        for umbral in umbrales:
            self.evaluar_umbral_personalizado(umbral)
           
"""
class UmbralAjustador:
    def __init__(self, model, X_test: pd.DataFrame, y_test: pd.Series):
        self.model = model
        self.X_test = X_test
        self.y_test = np.ascontiguousarray(y_test).astype(int).ravel()
        #self.y_test = np.array(y_test).ravel()
        #self.y_proba = self.model.predict_proba(self.X_test)[:, 1]
        proba_raw = self.model.predict_proba(self.X_test)
        if proba_raw > 1:
            self.y_proba = proba_raw[:, 1].ravel()
        else:
            self.y_proba = proba_raw.ravel()
    
    def evaluar_umbral_personalizado(self, umbral: float) -> dict:
        #Aplica un umbral específico y devuelve las métricas resultantes
        y_pred_custom = (self.y_proba >= umbral).astype(int).ravel()

        precision = precision_score(self.y_test, y_pred_custom, zero_division = 0)
        recall = recall_score(self.X_test, y_pred_custom, zero_division = 0)
        f1 = f1_score(self.y_test, y_pred_custom, zero_division = 0)
        print(f' --- Umbral: {umbral} --- ')
        print(f'Precisión : {precision:.4f} || Recall : {recall:.4f} || F1_score: {f1:.4f}\n')
        return {'umbral': umbral, 'precision': precision, 'F1': f1}

    def buscar_mejor_umbral(self, umbrales: list = [0.3, 0.5, 0.7, 0.8, 0.9]) -> None:
        #Itera sobre una lista de umbrales para encontrar el mejor desempeño.
        print('[TUNING] buscando el mejor umbral de decisión...')
        for umbral in umbrales:
            self.evaluar_umbral_personalizado(umbral)
 """       