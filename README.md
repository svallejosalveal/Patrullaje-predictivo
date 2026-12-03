Sistema Integrado de Patrullaje Inteligente y Optimización Prescriptiva

Simon Vallejos Alveal | Vicente Escalona Bustamante

1. Descripción del Proyecto

Este repositorio contiene la solución desarrollada para transformar el modelo tradicional de patrullaje policial caracterizado por una respuesta reactiva y saturación de recursos hacia un sistema preventivo y prescriptivo.

El sistema se compone de tres módulos articulados:
1. Pipeline Predictivo Supervisado: Estimación probabilística del riesgo de alta concentración delictual (DMCS) a nivel de cuadrante mediante modelos de ensamblado (XGBoost, Random Forest) tratando el desbalance severo de clases (Top 15% / Percentil 85) y evaluado con métricas robustas (PR-AUC, F1-Score).
2. Optimizador Prescriptivo Matemático: Asignación óptima de dotación de vehículos policiales modelada como el problema de la mochila binaria (Knapsack 0-1) e implementada mediante Programación Lineal Entera Mixta (MILP) con el solver "HiGHS" de "scipy.optimize.milp".
3. Centro de Mando Interactivo (BI): Aplicación web en Streamlit desarrollada bajo los principios de visualización analítica de Edward Tufte, incorporando despliegue cartográfico de cuadrantes, simulación de restricciones de flota en tiempo real y auditoría algorítmica local con TreeSHAP.

2. Arquitectura del Repositorio

El proyecto sigue una estructura limpia bajo principios de reproducibilidad científica (Spec-Driven Development):

text
├── app.py                                         # Aplicación interactiva de mando en Streamlit
├── informe-final-ml-bi.md                         # Informe técnico final de memoria del proyecto
├── presentacion-final-patrullaje-inteligente.pptx # Presentación ejecutiva editable (16:9)
├── requirements.txt                               # Dependencias del entorno virtual
└── README.md                                      # Documentación general y guía de reproducción

3. Requisitos y Dependencias

El entorno requiere Python 3.10+. Las librerías necesarias están especificadas en "requirements.txt":

* streamlit
* scipy >= 1.9.0 (Motor de optimización MILP con solver HiGHS)
* xgboost
* scikit-learn
* pandas
* numpy

4. Guía de Instalación y Ejecución Rápida

Paso 1: Clonar el repositorio
bash
git clone <URL_DEL_REPOSITORIO>
cd patrullaje-inteligente-biml

Paso 2: Instalar las dependencias
bash
pip install -r requirements.txt

Paso 3: Ejecutar la aplicación interactiva
bash
streamlit run app.py

La aplicación se abrirá automáticamente en su navegador web en `http://localhost:8501`.

5. Formulación Matemática de la Decisión Prescriptiva

Para superar las limitaciones de los mapas de calor estáticos, la asignación táctica de patrullas se formaliza como un problema de optimización entera:

$\max_{\{x_i\}} \sum_{i=1}^{N} \left( \hat{p}_i \cdot w_i \right) x_i$

Sujeto a:
$\sum_{i=1}^{N} c_i x_i \le B_{\text{flota}}$
$x_i \in \{0, 1\} \quad \forall i \in \{1, \dots, N\}$

Donde:
* $\hat{p}_i$: Probabilidad estimada por el modelo ML de que el cuadrante $i$ se sitúe en el percentil superior de riesgo.
* $w_i$: Ponderador de severidad de delitos de mayor connotación social (DMCS).
* $c_i$: Requerimiento operativo de vehículos para el cuadrante $i$ ($c_i \in \{1, 2\}$).
* $B_{\text{flota}}$: Presupuesto total de vehículos policiales disponibles para el turno.
* $x_i$: Variable de decisión binaria ($1$ si se asigna patrullaje preventivo prioritario, $0$ en caso de vigilancia basal).

6. División de Responsabilidades y Gobernanza

* Simón Vallejos Alveal: Arquitectura del pipeline de datos, ingeniería de variables espacio-temporales (rezagos y efecto derrame contiguo), entrenamiento de modelos supervisados (XGBoost), evaluación de curvas PR-AUC y extracción de valores SHAP.
* Vicente Escalona Bustamante: Formulación matemática del modelo prescriptivo (SciPy MILP), integración de restricciones operativas de flota, desarrollo del dashboard interactivo en Streamlit y diseño de la interfaz analítica bajo principios de Tufte.
