# 🏠 Predicción de Precios en Airbnb — Ciudades Europeas

Proyecto de Machine Learning desarrollado como parte del Máster en Ciencia de Datos e Inteligencia de Negocios (Universidad Complutense de Madrid).

## 📌 Objetivo

Predecir el precio de alojamientos en Airbnb en cuatro ciudades europeas (**Atenas, Barcelona, Londres y París**) a partir de características del alojamiento, del anfitrión y de la ubicación geográfica.

## 📊 Dataset

- **Fuente:** [Airbnb Prices in European Cities](https://www.kaggle.com/datasets/thedevastator/airbnb-prices-in-european-cities) (Kaggle)
- **Observaciones:** ~24.700 alojamientos (entre semana y fin de semana)
- **Variable objetivo:** `realSum` — precio total del alojamiento en euros

### Variables principales

| Variable | Tipo | Descripción |
|---|---|---|
| `room_type` | Categórica | Tipo de habitación (completa, privada, compartida) |
| `person_capacity` | Numérica | Capacidad máxima de personas |
| `host_is_superhost` | Binaria | Si el anfitrión es Superhost |
| `cleanliness_rating` | Numérica | Puntuación de limpieza (1–10) |
| `guest_satisfaction_overall` | Numérica | Satisfacción global del huésped (0–100) |
| `bedrooms` | Numérica | Número de habitaciones |
| `dist` | Numérica | Distancia al centro (km) |
| `metro_dist` | Numérica | Distancia al metro más cercano (km) |
| `attr_index` / `rest_index` | Numérica | Índice de atracciones y restaurantes cercanos |
| `city` | Categórica | Ciudad (Athens, Barcelona, London, Paris) |
| `day_type` | Categórica | Entre semana vs fin de semana |

---

## 🔧 Metodología

### 1. Limpieza y preprocesado
- Eliminación de variables redundantes (`room_shared`, `room_private`, versiones normalizadas de índices)
- Filtro de outliers extremos en precio (percentil 99)
- Transformación logarítmica de la variable objetivo para estabilizar la varianza

### 2. Feature Engineering
- **Target encoding geográfico:** las coordenadas `lat` y `lng` se agruparon en zonas (~1 km² de precisión) y se codificaron con el precio medio de la zona, con corrección bayesiana para zonas con pocas observaciones. Esto captura el efecto del barrio de forma continua e interpretable.
- **Variables dummy** para todas las variables categóricas
- **Estandarización** de todas las variables continuas antes del modelado

### 3. Selección de variables
Se compararon múltiples métodos de selección mediante validación cruzada repetida (4 grupos, 50 repeticiones):
- STEPAIC, STEPBIC (con distintos penalizaciones)
- STEPrepAIC, STEPrepBIC
- RFE (Recursive Feature Elimination)
- MMPC (Markov Blanket)

El prefiltro con **Random Forest** eliminó variables con importancia negativa antes de la selección formal.

### 4. Modelado y comparación
Se compararon dos familias de modelos para cada conjunto de variables seleccionado:

| Modelo | Descripción |
|---|---|
| Regresión lineal | Baseline interpretable |
| Red neuronal (avNNet) | 5 neuronas, decay=0.1, 500 iteraciones, 5 repeticiones |

La comparación se realizó mediante **RMSE** (error cuadrático medio) en validación cruzada repetida.

---

## 📈 Resultados

- La transformación logarítmica y el target encoding geográfico (`zona_target`) mejoraron significativamente la capacidad predictiva respecto a usar las coordenadas brutas.
- Las redes neuronales superaron a la regresión lineal en los conjuntos de variables finales.
- Las variables más relevantes fueron: **número de habitaciones, tipo de habitación, ciudad, distancia al centro y zona geográfica**.

---

## 🛠️ Herramientas y librerías

- **Lenguaje:** R
- `caret` — validación cruzada y entrenamiento de modelos
- `randomForest` — prefiltro de importancia de variables
- `MXM` — selección de variables con MMPC
- `ggplot2` + `patchwork` — visualización
- `corrplot` — análisis de correlaciones
- `dummies` — codificación de variables categóricas
- `doParallel` — procesamiento en paralelo

---

## 📁 Estructura del proyecto

```
airbnb-price-prediction/
│
├── Trabajo_1.R                  # Script principal de análisis y modelado
├── README.md                    # Este archivo
│
├── data/                        # Datos de entrada (no incluidos por tamaño)
│   ├── athens_weekdays.csv
│   ├── athens_weekends.csv
│   ├── barcelona_weekdays.csv
│   ├── barcelona_weekends.csv
│   ├── london_weekdays.csv
│   ├── london_weekends.csv
│   ├── paris_weekdays.csv
│   └── paris_weekends.csv
│
└── outputs/                     # Gráficos y tablas generados
    ├── nubes_de_puntos.pdf
    └── tabla_presencia_variables.html
```

---

## ▶️ Cómo reproducir el análisis

1. Descarga el dataset desde [Kaggle](https://www.kaggle.com/datasets/thedevastator/airbnb-prices-in-european-cities) y coloca los CSV en la carpeta `data/`
2. Ajusta el `setwd()` del script a tu directorio local
3. Instala las dependencias:
```r
install.packages(c("dummies", "ggplot2", "caret", "MASS", "MXM",
                   "plyr", "patchwork", "corrplot", "car",
                   "randomForest", "parallel", "doParallel", "kableExtra"))
```
4. Ejecuta `Trabajo_1.R` en RStudio

---

## 👩‍💻 Autora

**Alba Ayuso Cardona**  
Máster en Ciencia de Datos e Inteligencia de Negocios — UCM  
[LinkedIn](https://www.linkedin.com/in/alba-ayusocardona-970248218)
