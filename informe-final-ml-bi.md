Sistema Integrado de Machine Learning y Business Intelligence para la Predicción y Asignación Óptima de Patrullaje Policial por Cuadrante

Simón Vallejos Alveal | Vicente Escalona Bustamante  
Diciembre de 2026  

1. Definición del Problema de Negocio y Propuesta de Solución (MVP)

1.1 Contexto Operativo y Diagnóstico del Problema
En el ámbito de la seguridad pública municipal y policial en Chile, los recursos humanos y materiales destinados a la prevención del delito son estructuralmente limitados. Tradicionalmente, la planificación de las rondas de vigilancia preventiva en las Comisarías de Carabineros y Direcciones de Seguridad Vecinal se ha ejecutado bajo un paradigma reactivo o estático. Este modelo histórico asigna patrullajes en respuesta a incidentes ya consumados o distribuye cuadrículas de forma uniforme a lo largo del territorio comunal, ignorando la marcada heterogeneidad espaciotemporal de la actividad delictual.

Esta desconexión operativa genera dos ineficiencias críticas:
* Asignación redundante en zonas de baja demanda: Despliegue de vehículos en cuadrantes donde la probabilidad de disuasión es marginal respecto al costo de oportunidad del recurso.
* Sobrecarga y respuesta tardía en focos calientes: Sectores con alta concentración de delitos quedan descubiertos durante turnos críticos, degradando la eficacia preventiva del plan cuadrante.

1.2 Pregunta de Negocio
Para transformar este esquema hacia una gestión táctica basada en evidencia cuantitativa, se formula la siguiente interrogante estratégica:

> ¿Cómo anticipar mensualmente qué cuadrantes comunales presentan una alta concentración de Delitos de Mayor Connotación Social (DMCS), y de qué manera transformar esas probabilidades predictivas en un plan óptimo de asignación de patrullas bajo restricciones estrictas de dotación de flota?

1.3 Solución Propuesta: Minimum Viable Product (MVP)
Se desarrolla una solución analítica integral que recorre el ciclo analítico completo: Descriptiva $\to$ Predictiva $\to$ Prescriptiva.

El Producto Mínimo Viable (MVP) se estructura en tres componentes articulados:
* Componente Predictivo: Modelos de clasificación supervisada desarrollados en Scikit-Learn y XGBoost para estimar mensualmente la probabilidad $\hat{p}_i$ de que cada cuadrante i pertenezca al Top 15% (Percentil 85) de mayor criminalidad en la comuna durante el período subsiguiente t+1.
* Componente Prescriptivo: Modelo de optimización matemática de asignación de recursos formulado como un problema de la mochila binario (Knapsack 0-1) en Python, el cual traduce las probabilidades estimadas en decisiones operativas de patrullaje (x_i \in \{0, 1\}) maximizando el riesgo delictivo mitigado sujeto al número máximo de patrullas disponibles en el turno.
* Componente de Business Intelligence: Tablero de control interactivo diseñado bajo los principios de Edward Tufte, integrando mapas cartográficos vectoriales, matrices de decisión prescriptiva y tarjetas de explicabilidad local fundamentadas en TreeSHAP.

2. Caracterización de Usuarios Finales y Matriz de Riesgos de Datos

2.1 Perfil de Usuarios y Casos de Uso
La solución está dirigida a dos actores operacionales y estratégicos:

1. Comisario y Oficial de Operaciones (Carabineros de Chile):
   * Nivel de Decisión: Táctico-Operativo (Semanal y Mensual).
   * Caso de Uso: Distribución del servicio de guardia y asignación territorial de vehículos policiales. Requiere priorizar los cuadrantes críticos del mes entrante y comprender los factores causales locales (mediante valores SHAP) para instruir medidas preventivas específicas (por ejemplo, fiscalización vehicular frente a robo de accesorios vs. patrullaje de infantería en paseos peatonales).
2. Director de Seguridad Pública Municipal:
   * Nivel de Decisión: Estratégico y Presupuestario.
   * Caso de Uso: Asignación de camionetas de patrullaje comunitario e inspectores municipales en convenios OS-14. Utiliza el simulador de flota para justificar requerimientos presupuestarios ante el Concejo Municipal en función del porcentaje de riesgo comunal que queda descubierto según la dotación disponible.

2.2 Matriz de Gestión de Riesgos de Datos
En consonancia con los principios de diagnóstico de datos y buenas prácticas analíticas, se identifican y mitigan los siguientes riesgos metodológicos:

| Riesgo Metodológico / Técnico | Impacto Potencial | Estrategia de Mitigación Implementada |
| :--- | :--- | :--- |
| Desfase temporal en registros CEAD (Data Leakage) | Filtración de datos futuros en el entrenamiento por retrasos en la carga administrativa. | Partición temporal honesta (Out-of-Time Split): Bloque histórico continuo (2020 a 2024) para entrenamiento y año 2025 aislado exclusivamente para evaluación final. |
| Sesgo por Cifra Negra (MNAR) | Las denuncias policiales no representan la criminalidad real total debido a subreporte no aleatorio (Missing Not At Random). | No imputar denuncias artificiales con promedios o vecinos cercanos, ya que distorsionaría el fenómeno real. Se delimita formalmente que el modelo predice demanda registrada ante el sistema penal. |
| Distorsión estructural por COVID-19 (2020–2021) | Cuarentenas dinámicas y restricciones de movilidad urbana modificaron las series históricas de base. | Incorporación de variables de control temporal de confinamiento y ponderación de rezagos delictivos que priorizan el comportamiento delictual post-pandemia. |
| Colinealidad espacial en valores SHAP | Variables geográficas contiguas dividen el crédito explicativo en modelos basados en árboles. | Análisis de correlación de Spearman (1 - |\rho|) y reporte consolidado de variables espaciales en la interfaz del usuario para evitar lecturas fragmentadas. |
| Desplazamiento delictual (Spatial Spillover) | La presencia policial intensiva en cuadrantes priorizados puede trasladar temporalmente el delito a cuadrantes vecinos. | Inclusión sistemática de variables de rezago espacial (t-1 en zonas limítrofes) dentro de la matriz de características explicativas. |

3. Esquema de Arquitectura Integral de Datos BI / BA

3.1 Flujo Integral del Sistema
El sistema opera a través de cinco capas modulares y secuenciales:

[1. Fuentes de Datos]
    CEAD (Subsecretaría de Prevención del Delito: 2020-2025)
    IDE Chile / Carabineros: Capas vectoriales Shapefiles (.shp)
            │
            ▼
[2. Ingesta, Cruce Espacial y Feature Engineering]
    Filtro de consistencia y cruce alfanumérico-espacial (GeoPandas)
    Generación de rezagos (t-1, t-2, t-12), medias móviles y estacionalidad
    Matriz analítica: 3.600 observaciones (50 cuadrantes × 72 meses)
            │
            ▼
[3. Machine Learning Pipeline]
    Partición honesta: Train (2020-2024, 80%) / Test (2025, 20%)
    ColumnTransformer: Estandarización numérica
    Modelos: Baseline (Regresión Logística), Random Forest y XGBoost
    Optimización: 5-Fold Stratified CV, PR-AUC, F1-Score y TreeSHAP
            │
            ▼  Vector de probabilidades de riesgo: p̂_i
[4. Analítica Prescriptiva]
    Problema de la Mochila Binario (Knapsack 0-1) resuelto vía MILP
    Maximización de riesgo comunal mitigado sujeto a flota disponible B
            │
            ▼  Plan operativo óptimo: x_i ∈ {0, 1}
[5. Capa de Salida y Business Intelligence]
    Dashboard interactivo (Streamlit / Power BI)
    Mapa térmico cartográfico, panel de asignación y drivers SHAP locales

3.2 Justificación Técnica de la Arquitectura
* Modularidad e Independencia: Cada etapa opera mediante interfaces desacopladas. La capa prescriptiva recibe exclusivamente un vector estructurado de probabilidades calibradas \hat{p}_i, lo que permite actualizar los modelos predictivos sin alterar la lógica de optimización de operaciones.
* Encapsulamiento en Pipelines: Las transformaciones estadísticas de variables se procesan dentro de objetos `Pipeline` de Scikit-Learn ajustados exclusivamente sobre el conjunto de entrenamiento de cada pliegue, erradicando cualquier fuga de información hacia los datos de validación.
* Orientación a la Decisión: A diferencia de los repositorios analíticos estáticos, la arquitectura conecta directamente el aprendizaje supervisado con la formulación prescriptiva, satisfaciendo el principio de que los datos adquieren valor cuando orientan directamente una asignación física de recursos.

4. Metodología de Machine Learning y Formulación Prescriptiva

4.1 Definición Matemática del Problema Supervisado
Sea un conjunto de datos indexado por cuadrante $i \in \{1, \dots, N\}$ y mes $t \in \{1, \dots, T\}$, con $N = 50$ cuadrantes y $T = 72$ meses (2020 a 2025), consolidando un volumen de 3.600 observaciones cuadrante-mes.

Para cada observación (i, t), se construye un vector de características $\mathbf{x}_{i,t} \in \mathbb{R}^p$ utilizando información histórica estrictamente previa a t:
* Rezagos univariados: Delitos registrados en t-1, t-2 y t-12 (captura de inercia y estacionalidad anual).
* Promedios móviles: Ventanas móviles de 3 y 6 meses por cuadrante.
* Rezagos espaciales: Incidencia promedio agregada de los cuadrantes contiguos durante t-1.
* Componentes de calendario: Variables dicotómicas para meses de verano (diciembre a febrero) y presencia de feriados prolongados.

La variable objetivo binaria Y_{i,t} \in \{0, 1\} se define formalmente como:

Y_{i,t} = \begin{cases} 1, & \text{si los DMCS en el cuadrante } i \text{ durante el mes } t \text{ superan el percentil 85 comunal.} \\ 0, & \text{en caso contrario (Riesgo Normal).} \end{cases}

Esta formulación induce un desbalance de clases de 85% de observaciones en clase 0 frente a 15% en clase 1 (ratio 1:5.7).

4.2 Modelos Evaluados y Manejo del Desbalance
Se contrastan tres familias de algoritmos:
1. Regresión Logística (Baseline Interpretable): Modela la probabilidad logística mediante la función sigmoide:
   $$P(Y=1 \mid \mathbf{x}) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$
   con regularización $L_2$ para penalizar pesos excesivos.
2. Random Forest Classifier: Ensamble por bagging de árboles descorrelacionados con remuestreo bootstrap, configurado con `class_weight="balanced"` para asignar pesos inversamente proporcionales a las frecuencias muestrales de cada clase.
3. XGBoost Classifier (Algoritmo Principal): Ensamble por boosting secuencial con regularización sobre la complejidad estructural del árbol:
   $$\mathcal{L} = \sum_{j} l(y_j, \hat{y}_j) + \sum_{k} \left( \gamma T_k + \frac{1}{2}\lambda \sum_{m=1}^{T_k} w_{km}^2 \right)$$
   Para compensar el desbalance de 1:5.7, se ajusta el hiperparámetro `scale_pos_weight = 5.67`.

4.3 Estrategia de Validación y Descarte del Accuracy
* Invalidez del Accuracy: Un clasificador trivial que prediga constantemente la clase 0 obtendría un 85% de exactitud (*accuracy*), fallando en detectar el 100% de los cuadrantes en situación crítica.
* Métricas Principales: Se adopta el área bajo la curva de Precisión-Recall (PR-AUC / *Average Precision*) como criterio rector de optimización, complementado con la sintonización del umbral de decisión (*Threshold Tuning*) sobre el F1-Score:
  F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}

4.4 Formulación Matemática del Optimizador Prescriptivo
La analítica prescriptiva resuelve la brecha entre estimación de riesgo y asignación de recursos mediante un problema de la mochila binario (Knapsack 0-1):

Parámetros del Sistema:
* N = 50: Número de cuadrantes de la comuna.
* p_i: Probabilidad calibrada de riesgo generada por XGBoost para el cuadrante i en el período t+1.
* w_i: Ponderador de gravedad delictual derivado de la proporción histórica de delitos violentos en el cuadrante i.
* c_i: Dotación de patrullas requeridas para brindar cobertura efectiva al cuadrante i (c_i \in \{1, 2\}).
* B: Flota total de patrullas disponibles en la dotación de la comisaría durante el turno de servicio.

Variables de Decisión:
x_i \in \{0, 1\} \quad \forall i \in \{1, \dots, N\}
Donde x_i = 1 indica asignación de patrullaje intensivo prioritario al cuadrante i, y x_i = 0 denota patrullaje estándar o basal.

Modelo de Programación Entera Mixta (MILP):
\max_{\mathbf{x}} \sum_{i=1}^{N} (\hat{p}_i \cdot w_i) \cdot x_i
\text{sujeto a} \quad \sum_{i=1}^{N} c_i \cdot x_i \le B
x_i \in \{0, 1\} \quad \forall i \in \{1, \dots, N\}

La resolución exacta se ejecuta en tiempo polinomial mediante algoritmos de Branch-and-Cut (implementados en SciPy MILP / PuLP con solver HiGHS o CBC), garantizando optimalidad global en milisegundos.

5. Diseño del Dashboard de Business Intelligence e Interfaz Operativa

5.1 Principios de Visualización de Edward Tufte
En correspondencia con los fundamentos de Business Intelligence, la interfaz gráfica sigue tres directrices de diseño cuantitativo:
* Maximización del Data-Ink Ratio: Eliminación de cuadrículas densas, degradados y gráficos 3D decorativos. La totalidad de la tinta gráfica comunica información cartográfica o métricas operacionales.
* Paleta Neutra con Acentos Semánticos: Fondos grises claros y bordes suaves para información de contexto, reservando el color rojo carmesí (#D9381E) exclusivamente para los cuadrantes clasificados en alerta Top 15% y el azul acero (#2C5E8A) para las asignaciones prioritarias confirmadas.
* Contexto Cuantitativo Obligatorio: Ningún ratio delictivo se presenta aislado. En cumplimiento del principio de que una tasa sin su tamaño muestral carece de validez, cada indicador territorial exhibe explícitamente el número absoluto de denuncias del período previo (n) y el volumen poblacional del cuadrante.

5.2 Estructura y Funcionalidad de la Interfaz
La plataforma se distribuye en tres paneles coordinados:
1. Mapa Cartográfico Vectorial: Visualización espacial construida a partir de los polígonos Shapefile (.shp). Diferencia geográficamente los sectores de riesgo prioritario en la comuna.
2. Panel de Asignación Táctica en Tiempo Real: Tabla interactiva que sincroniza los resultados del optimizador MILP. Cuenta con un control deslizante (slider) que permite al oficial simular escenarios según la dotación de patrullas disponibles (de 5 a 30 vehículos), recalculando la cobertura de forma instantánea.
3. Módulo de Explicabilidad Local (TreeSHAP): Al seleccionar un cuadrante específico, se despliega un gráfico de barras horizontales con los factores que explican la probabilidad predicha (rezagos de robos violentos, efecto derrame desde zonas adyacentes y factores estacionales), posibilitando una intervención policial informada y auditable.

6. Gobernanza del Repositorio, Spec-Driven Development y Conclusiones

6.1 Control de Versiones y Estructura del Código
El repositorio del proyecto sigue las directrices de Spec-Driven Development y reproducibilidad científica:

prediccion-delitos-cuadrante/
├── README.md                   <- Documentación general, instalación y guía de réplica
├── environment.yml             <- Entorno reproducible (Python 3.11, SciPy, XGBoost, Streamlit)
├── data/
│   ├── raw/                    <- Registros del CEAD y capas Shapefiles (.shp)
│   └── processed/              <- Matriz consolidada de 3.600 observaciones cuadrante-mes
├── notebooks/
│   ├── 01_eda_descriptivo.ipynb   <- Análisis de tendencias, estacionalidad y desbalance
│   └── 02_inspeccion_shap.ipynb   <- Diagnóstico de importancia de variables y colinealidad
├── src/
│   ├── __init__.py
│   ├── etl_geo.py              <- Cruce geoespacial vectorial y limpieza de geometrías
│   ├── feature_engineering.py  <- Construcción de rezagos y medias móviles
│   ├── models_ml.py            <- Pipeline de entrenamiento, 5-Fold Stratified CV y métricas
│   └── prescriptive_opt.py     <- Formulación y resolución MILP del problema de la mochila
└── app/
    └── streamlit_app.py        <- Dashboard interactivo con mapas y principios de Tufte

6.2 Distribución de Responsabilidades entre los Autores
* Simón Vallejos Alveal:
  * Diseño del pipeline ETL geoespacial y georreferenciación de capas Shapefile (etl_geo.py).
  * Implementación del tablero interactivo en Streamlit aplicando la filosofía de diseño de Tufte (streamlit_app.py).
  * Gobernanza del repositorio en GitHub, documentación del README.md y aseguramiento de la reproducibilidad del entorno.
* Vicente Escalona Bustamante:
  * Formulación matemática y experimentación de los algoritmos supervisados en Scikit-Learn y XGBoost (models_ml.py).
  * Implementación de la validación cruzada estratificada, calibración de umbrales (Threshold Tuning) y análisis explicativo con TreeSHAP.
  * Formulación matemática e implementación computacional del optimizador prescriptivo de asignación de patrullas (prescriptive_opt.py).

6.3 Conclusiones Principales
1. Cierre del Ciclo Analítico: La transición de modelos predictivos hacia herramientas prescriptivas resuelve la limitación operativa de las fuerzas policiales, convirtiendo probabilidades abstractas en planes físicos de asignación con uso óptimo de recursos escasos.
2. Rigor Metodológico frente al Desbalance: El descarte del accuracy y la priorización de PR-AUC junto con el ajuste del umbral de decisión permitieron aislar el Top 15% de cuadrantes críticos sin incurrir en falsas alarmas desproporcionadas.
3. Transparencia y Adopción Operativa: La integración de TreeSHAP y la aplicación de los principios de diseño de Edward Tufte garantizan que el sistema no opere como una caja negra, entregando a comisarios y autoridades municipales información accionable y respaldada cuantitativamente.

7. Referencias Bibliográficas

* Subsecretaría de Prevención del Delito (2025). Centro de Estudios y Análisis del Delito (CEAD): Estadísticas oficiales de denuncias de Delitos de Mayor Connotación Social por cuadrante policial. Gobierno de Chile.
* James, G., Witten, D., Hastie, T., & Tibshirani, R. (2023). An Introduction to Statistical Learning: with Applications in Python. Springer.
* Molnar, C. (2022). *Interpretable Machine Learning: A Guide for Making Black Box Models Explainable*.
* Tufte, E. R. (2001). *The Visual Display of Quantitative Information* (2nd ed.). Graphics Press.
* Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.
* Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. *Nature Methods*, 17(3), 261–272.
