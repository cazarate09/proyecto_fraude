import os
import pandas as pd
import requests
import kagglehub 
from kagglehub import KaggleDatasetAdapter


class CargarDatos:
    def __init__(self, archivo: str, encoding: str = 'utf-8'):
        self.archivo = archivo
        #self.encoding = None
        self.df = None
        self.ruta_archivo = None

    def obtener_ruta_local(self) -> str:
        """
        Utiliza kagglehub para descargar o localizar el dataset en la caché local 
        y retorna la ruta absoluta del archivo CSV para que PySpark pueda leerlo.
        """
        try:
            print('[KAGGLE] Verificando y obteniendo la ruta del dataset desde Kaggle Hub')
            #dataset_download descarga los archivos en la caché y regresa la ruta
            path_dir = kagglehub.dataset_download('ealaxi/paysim1')

            #Se une la ruta del directorio con el nombre del archivo CSV
            self.ruta_archivo = os.path.join(path_dir, self.archivo)
            print(f'[KAGGLE] Ruta local obtenida con éxito: {self.ruta_archivo}')
            return self.ruta_archivo

        except Exception as error:
            print(f'[KAGGLE] Ocurrió un error al obtener la ruta del dataset: {error}')
            return None

    def cargar_desde_API(self) -> pd.DataFrame | None:
        try:
            self.df = kagglehub.dataset_load(
                KaggleDatasetAdapter.PANDAS,
                'ealaxi/paysim1',
                self.archivo
            )
            print('[KAGGLE] Cargué en Pandas desde la API')
            #print(self.df.head(4))
            print(self.df.columns)
            return self.df
        except requests.exceptions.HTTPError as error:
            if error.response.status_code == 403:
                print('Error 403: El servidor denegó el acceso al recurso, revise el usuario y contraseña...')
            else:
                print(f'Ocurrió un error de otro tipo {error}')
            return None
        except requests.exceptions.ConnectionError:
            print('Error en la conexión de red  o en la conexión de Internet...')
            return None
        except Exception as error:
            print(f'Se presentó un error inestperado al acargar en Pandas {error}')
            return None

    def resumen_inicial(self) -> dict:
        if self.df is None:
            raise ValueError('No se cargaron correctamente los datos del dataset')
        resumen ={
            'Total_filas': self.df.shape[0],
            'Total_columnas': self.df.shape[1],
            'Valores_nulos': self.df.isnull().sum().sum(),
            'Distribucuion': self.df['Class'].value_counts().to_dict() if 'Class' in self.df.columns else 'columna Class no encntrada'
        }
        return resumen

    
    """def cargar_datos_local(self) -> pd.DataFrame | None:
        try:
            print('[LOG] Descargando archivo o verificando dataset en caché de Kagglehub... ')
            path = kagglehub.dataset_download('ealaxi/paysim1')
            archivo_completo = os.path.join(path, self.archivo)

            print(f'[LOG] Leyendo el archivo CSV desde la ruta {archivo_completo}')
            self.df = pd.read_csv(archivo_completo, encoding = 'latin-1')
            
            print('[LOG] Dataset cargado con éxito. Dimensiones: {self.df.shape}')
            print(self.df.head(4))
            return self.df
        except Exception as error:
            print(f'[ERROR] Se presentó un error inesperado {error}')
            return None
    """    
