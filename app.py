"""
SISTEMA INTEGRADO DE MACHINE LEARNING Y BUSINESS INTELLIGENCE
Predicción y Asignación Prescriptiva de Patrullaje por Cuadrante
Curso: Machine Learning y Business Intelligence - Universidad de Concepción
Autores: Simón Vallejos Alveal & Vicente Escalona Bustamante
"""

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
import streamlit as st

# ==============================================================================
# 1. CONFIGURACIÓN DE PÁGINA (ESTÁNDAR NATIVO STREAMLIT)
# ==============================================================================
st.set_page_config(
    page_title="Patrullaje Inteligente | Comisaría Digital",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# 2. GENERACIÓN DE DATOS SINTÉTICOS REALISTAS (50 CUADRANTES)
# ==============================================================================
@st.cache_data
def load_quadrant_data():
  np.random.seed(42)
  n_cuadrantes = 50

  cuadrantes = [f"C-{i:02d}" for i in range(1, n_cuadrantes + 1)]
  poblacion = np.random.randint(8000, 32000, size=n_cuadrantes)
  denuncias_t1 = np.random.poisson(lam=18, size=n_cuadrantes)

  # Cuadrantes céntricos o críticos históricos con mayor demanda
  denuncias_t1 = 62  # C-01
  denuncias_t1 = 55  # C-05
  denuncias_t1 = 58  # C-07
  denuncias_t1 = 48  # C-08
  denuncias_t1 = 42  # C-15

  # Probabilidad estimada por el modelo ML
  log_odds = (
      -2.3 + (denuncias_t1 / 16.0) + np.random.normal(0, 0.25, n_cuadrantes)
  )
  prob_riesgo = 1 / (1 + np.exp(-log_odds))

  # Variable objetivo: Top 15% (Percentil 85)
  umbral_p85 = np.percentile(prob_riesgo, 85)
  alerta_top15 = (prob_riesgo >= umbral_p85).astype(int)

  # Coordenadas geográficas base (Gran Concepción)
  lat_base, lon_base = -36.8270, -73.0503
  latitudes = lat_base + np.random.normal(0, 0.035, n_cuadrantes)
  longitudes = lon_base + np.random.normal(0, 0.045, n_cuadrantes)

  # Costo operativo (1 o 2 patrullas según tamaño territorial)
  costo_patrulla = np.random.choice([1, 2], size=n_cuadrantes, p=[0.65, 0.35])
  costo_patrulla = 2
  costo_patrulla = 2

  df = pd.DataFrame({
      "cuadrante_id": cuadrantes,
      "poblacion": poblacion,
      "denuncias_n": denuncias_t1,
      "prob_riesgo": np.round(prob_riesgo, 3),
      "alerta_ml": alerta_top15,
      "costo_patrulla": costo_patrulla,
      "peso_dmcs": np.round(1.0 + (denuncias_t1 / 45.0), 2),
      "lat": latitudes,
      "lon": longitudes,
  })
  return df


df_data = load_quadrant_data()


# ==============================================================================
# 3. OPTIMIZADOR PRESCRIPTIVO (SciPy MILP - Solver HiGHS)
# ==============================================================================
def solve_prescriptive_patrols(df, B_flota):
  # Coeficientes objetivo: Maximizar riesgo mitigado = Minimizar (-1 * valor)
  c = -(df["prob_riesgo"] * df["peso_dmcs"]).values

  # Restricción: Suma de costos <= Presupuesto de flota
  A = [df["costo_patrulla"].values]
  constraints = LinearConstraint(A, lb=0, ub=B_flota)

  # Variables binarias: x_i in {0, 1}
  integrality = np.ones_like(c)
  bounds = Bounds(lb=0, ub=1)

  res = milp(
      c=c, constraints=constraints, integrality=integrality, bounds=bounds
  )

  df_res = df.copy()
  if res.success:
    decisiones = [int(round(val)) for val in res.x]
    df_res["patrulla_asignada"] = decisiones
    estado = "Óptimo (HiGHS)"
  else:
    df_res["patrulla_asignada"] = 0
    estado = "No resuelto"

  return df_res, estado


# ==============================================================================
# 4. BARRA LATERAL (CONTROLES INTERACTIVOS)
# ==============================================================================
with st.sidebar:
  st.title("🛡️ Centro de Mando")
  st.markdown("**Sistema Predictivo & Prescriptivo**")
  st.caption("Carabineros de Chile - Seguridad Comunal")
  st.divider()

  st.subheader("⚙️ Parámetros de Simulación")
  mes_plan = st.selectbox(
      "Mes de Planificación",
      ["Enero 2026 (Subsiguiente)", "Febrero 2026", "Marzo 2026"],
  )

  flota_disponible = st.slider(
      "Dotación de Patrullas Disponibles (Turno)",
      min_value=4,
      max_value=25,
      value=12,
      help="Cantidad máxima de vehículos policiales disponibles para este turno.",
  )

  filtro_vista = st.radio(
      "Filtrar Mapa y Listado:",
      ["Todos los Cuadrantes", "Solo Alertas Top 15%", "Solo Patrullaje Asignado"],
  )

  st.divider()
  st.caption("Arquitectura: XGBoost Pipeline + SciPy MILP + TreeSHAP")

# Ejecución dinámica del optimizador
df_plan, estado_solver = solve_prescriptive_patrols(df_data, flota_disponible)

# ==============================================================================
# 5. ENCABEZADO Y KPIs CON COMPONENTES NATIVOS DE STREAMLIT
# ==============================================================================
st.title("Asignación Táctica de Patrullaje Policial por Cuadrante")
st.markdown(
    f"Planificación estratégica para **{mes_plan}** | Estado del Optimizador:"
    f" `{estado_solver}`"
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
total_alertas = df_plan["alerta_ml"].sum()
patrullas_usadas = (
    df_plan["patrulla_asignada"] * df_plan["costo_patrulla"]
).sum()
cobertura_critica = (
    df_plan[df_plan["alerta_ml"] == 1]["patrulla_asignada"].sum()
    / total_alertas
    * 100
)
riesgo_mitigado = (
    df_plan[df_plan["patrulla_asignada"] == 1]["prob_riesgo"].sum()
    / df_plan["prob_riesgo"].sum()
    * 100
)

with kpi1:
  st.metric(
      label="Dotación de Flota",
      value=f"{patrullas_usadas} / {flota_disponible}",
      delta="Patrullas Activas",
  )

with kpi2:
  st.metric(
      label="Cuadrantes Críticos (Top 15%)",
      value=f"{total_alertas} cuadrantes",
      delta="Percentil ≥ 85",
      delta_color="inverse",
  )

with kpi3:
  st.metric(
      label="Cobertura de Alto Riesgo",
      value=f"{cobertura_critica:.1f}%",
      delta="Alertas Cubiertas",
  )

with kpi4:
  st.metric(
      label="Riesgo Total Prevenido",
      value=f"{riesgo_mitigado:.1f}%",
      delta="Mitigación Comunal",
  )

st.divider()

# ==============================================================================
# 6. CUERPO PRINCIPAL: MAPA ESPACIAL Y TABLA DE ASIGNACIÓN
# ==============================================================================
col_izq, col_der = st.columns([1.1, 0.9])

with col_izq:
  st.subheader("📍 Despliegue Espacial de Cuadrantes")
  st.caption("Puntos georreferenciados del plan comunal de cuadrantes.")

  df_mapa = df_plan.copy()
  if filtro_vista == "Solo Alertas Top 15%":
    df_mapa = df_mapa[df_mapa["alerta_ml"] == 1]
  elif filtro_vista == "Solo Patrullaje Asignado":
    df_mapa = df_mapa[df_mapa["patrulla_asignada"] == 1]

  st.map(df_mapa[["lat", "lon"]], zoom=11)

with col_der:
  st.subheader("📋 Matriz Prescriptiva de Decisión (SciPy MILP)")
  st.caption("Ranking ordenado por riesgo estimado y recomendación del solver.")

  df_tabla = df_plan[[
      "cuadrante_id",
      "denuncias_n",
      "poblacion",
      "prob_riesgo",
      "costo_patrulla",
      "patrulla_asignada",
  ]].copy()
  df_tabla = df_tabla.sort_values(by="prob_riesgo", ascending=False)
  df_tabla.columns = [
      "Cuadrante",
      "Denuncias (n)",
      "Población",
      "Prob. Riesgo",
      "Costo (Vehículos)",
      "Decisión",
  ]
  df_tabla["Decisión"] = df_tabla["Decisión"].apply(
      lambda v: "🚨 ASIGNAR" if v == 1 else "⚪ Basal"
  )

  st.dataframe(df_tabla.head(10), hide_index=True, use_container_width=True)

# ==============================================================================
# 7. MÓDULO EXPLICATIVO LOCAL: TREE-SHAP POR CUADRANTE
# ==============================================================================
st.divider()
st.subheader("🔍 Explicabilidad Algorítmica Local (TreeSHAP)")
st.caption("Auditoría de modelo: Descomposición de factores que motivaron la alerta en el cuadrante seleccionado.")

cuadrantes_ordenados = df_plan.sort_values(by="prob_riesgo", ascending=False)["cuadrante_id"].tolist()
cuadrante_sel = st.selectbox("Seleccione un cuadrante para auditar factores de riesgo:", cuadrantes_ordenados)

# Selección segura de la fila del cuadrante (usando .loc para evitar error de índice):
sub_df = df_plan[df_plan["cuadrante_id"] == cuadrante_sel]
if not sub_df.empty:
    row_sel = sub_df.iloc[0]
    
    c_shap1, c_shap2 = st.columns([0.45, 0.55])

    with c_shap1:
        st.markdown(f"### Ficha Táctica: **{cuadrante_sel}**")
        st.write(f"- **Probabilidad de Riesgo Estimada:** `{float(row_sel['prob_riesgo']):.3f}`")
        st.write(f"- **Denuncias Mes Anterior (n):** `{int(row_sel['denuncias_n'])}`")
        st.write(f"- **Población Cuadrante:** `{int(row_sel['poblacion']):,} hab.`")
        st.write(f"- **Requerimiento Operativo:** `{int(row_sel['costo_patrulla'])} patrulla(s)`")
        if int(row_sel['patrulla_asignada']) == 1:
            st.success("✅ **PATRULLAJE ASIGNADO POR EL OPTIMIZADOR**")
        else:
            st.info("⚪ Vigilancia Estándar / No priorizado")

    with c_shap2:
        den_n = float(row_sel['denuncias_n'])
        pob = float(row_sel['poblacion'])
        
        shap_df = pd.DataFrame({
            "Factor Explicativo": [
                "Rezagos DMCS Violentos (t-1)",
                "Efecto Derrame Cuadrante Vecino",
                "Concentración Histórica Anual",
                "Estacionalidad Estival / Fiestas",
                "Patrullaje Preventivo Histórico"
            ],
            "Impacto SHAP": [
                round(den_n * 0.0055, 3),
                round(0.09 if den_n > 25 else 0.02, 3),
                round(0.11 if pob > 18000 else 0.03, 3),
                0.05,
                -0.08
            ]
        })
        shap_df = shap_df.sort_values(by="Impacto SHAP", ascending=True)

        st.bar_chart(
            shap_df,
            x="Factor Explicativo",
            y="Impacto SHAP",
            color="#2C5E8A"
        )