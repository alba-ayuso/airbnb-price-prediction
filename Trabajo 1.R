# =============================================================================
# TRABAJO MACHINE LEARNING - REGRESIÓN CON REDES NEURONALES
# Dataset: Airbnb Prices in European Cities
# Variable objetivo: realSum (precio total del alojamiento)
# Ciudades: Athens, Barcelona, London, Paris
# =============================================================================

# -----------------------------------------------------
# 0. LIBRERÍAS Y FUNCIONES DE CLASE
# -----------------------------------------------------

library(dummies)
library(ggplot2)
library(caret)
library(MASS)
library(MXM)
library(plyr)
library(patchwork)
library(corrplot)
library(car)
library(randomForest)
library(parallel)
library(doParallel)
library(kableExtra)

setwd("C:/Users/ayuso/OneDrive/Desktop/Máster UCM/Técnicas de Machine Learning/Trabajo 1")

# Cargar funciones de clase
source("cruzadas avnnet y lin.R")
source("funcion steprepetido.R")
source("funcion seleccion modelos.R")
source("funcion crear_tabla_modelos.R")
source("funcion crear_tabla_modelos presencia.R")


# =============================================================================
# 1. CARGA Y UNION DE FICHEROS
# =============================================================================

load_airbnb <- function(city, day_type) {
  filename <- paste0(tolower(city), "_", day_type, "s.csv")
  df <- read.csv(filename)
  df$city     <- city
  df$day_type <- day_type
  return(df)
}

athens_wd    <- load_airbnb("athens",    "weekday")
athens_we    <- load_airbnb("athens",    "weekend")
barcelona_wd <- load_airbnb("barcelona", "weekday")
barcelona_we <- load_airbnb("barcelona", "weekend")
london_wd    <- load_airbnb("london",    "weekday")
london_we    <- load_airbnb("london",    "weekend")
paris_wd     <- load_airbnb("paris",     "weekday")
paris_we     <- load_airbnb("paris",     "weekend")

data <- rbind(athens_wd, athens_we,
              barcelona_wd, barcelona_we,
              london_wd, london_we,
              paris_wd, paris_we)

data$X <- NULL

cat("Dimensiones del dataset combinado:", dim(data), "\n")

# =============================================================================
# 2. DESCRIPCION INICIAL DE LOS DATOS
# =============================================================================

# Variables del dataset:
# realSum                    -> VARIABLE OBJETIVO: precio total en euros
# room_type                  -> categorica: "Entire home/apt", "Private room", "Shared room"
# room_shared                -> binaria: habitacion compartida (True/False)
# room_private               -> binaria: habitacion privada (True/False) [redundante con room_type]
# person_capacity            -> numerica: capacidad maxima de personas
# host_is_superhost          -> binaria: el anfitrion es superhost (True/False)
# multi                      -> binaria: anfitrion con multiples alojamientos (0/1)
# biz                        -> binaria: alojamiento de uso empresarial (0/1)
# cleanliness_rating         -> numerica: puntuacion de limpieza (1-10)
# guest_satisfaction_overall -> numerica: satisfaccion global del huesped (0-100)
# bedrooms                   -> numerica: numero de habitaciones
# dist                       -> numerica: distancia al centro (km)
# metro_dist                 -> numerica: distancia a metro mas cercano (km)
# attr_index                 -> numerica: indice de atractivos turisticos cercanos
# attr_index_norm            -> version normalizada de attr_index (REDUNDANTE)
# rest_index                 -> numerica: indice de restaurantes cercanos
# rest_index_norm            -> version normalizada de rest_index (REDUNDANTE)
# lng, lat                   -> coordenadas geograficas
# city                       -> categorica: ciudad (athens/barcelona/london/paris)
# day_type                   -> categorica: weekday / weekend

str(data)
summary(data)

cat("\nDistribucion por ciudad y tipo de dia:\n")
table(data$city, data$day_type)

# =============================================================================
# 3. DEPURACION DE DATOS
# =============================================================================

# --- 3.1 Missings ---
cat("\nMissings por variable:\n")
colSums(is.na(data))
# Sin missings en este dataset

# --- 3.2 Eliminar variables redundantes o innecesarias ---
# attr_index_norm y rest_index_norm son versiones normalizadas -> eliminamos
# room_private es redundante con room_type -> eliminamos
# room_shared es redundante con room_type -> eliminamos
# NOTA: lng y lat NO se eliminan aqui. Se usan mas adelante para crear
# la variable zona_target (target encoding geografico por microzona),
# que captura el efecto del barrio de forma interpretable.
# Una vez creada zona_target, se eliminaran las coordenadas crudas.

data$attr_index_norm <- NULL
data$rest_index_norm <- NULL
data$room_private    <- NULL
data$room_shared     <- NULL

# --- 3.3 Tratamiento de outliers en realSum ---
# realSum tiene outliers extremos (maximo ~18.000 EUR) que son casos
# excepcionales no representativos del mercado general y que distorsionan
# el modelo. Eliminamos observaciones por encima del percentil 99.

summary(data$realSum)
quantile(data$realSum, probs = c(0.90, 0.95, 0.99, 0.999))

p99 <- quantile(data$realSum, 0.99)
cat("Percentil 99 de realSum:", p99, "\n")
cat("Observaciones antes del filtro:", nrow(data), "\n")

data <- data[data$realSum <= p99, ]
cat("Observaciones despues del filtro:", nrow(data), "\n")
cat("Observaciones eliminadas:", 24794 - nrow(data),
    "(menos del 1% del total)\n")

# --- 3.4 Variable objetivo: transformacion logaritmica ---
# Incluso tras el filtro, realSum sigue siendo asimetrica.
# Aplicamos log para estabilizar varianza y mejorar linealidad con las inputs.

par(mfrow = c(1, 2))
hist(data$realSum,
     main = "realSum (sin filtro p99)",
     xlab = "Precio (EUR)", col = "steelblue", breaks = 100)

data$log_realSum <- log(data$realSum)

hist(data$log_realSum,
     main = "log(realSum) - distribucion final",
     xlab = "log(Precio EUR)", col = "darkorange", breaks = 60)
par(mfrow = c(1, 1))

# A partir de aqui trabajamos con log_realSum como variable dependiente
data$realSum <- NULL

# --- 3.4 Boxplots descriptivos ---

ggplot(data, aes(x = city, y = log_realSum, fill = city)) +
  geom_boxplot() +
  labs(title = "Precio (log) por ciudad", x = "Ciudad", y = "log(Precio EUR)") +
  theme_minimal() + theme(legend.position = "none")

ggplot(data, aes(x = room_type, y = log_realSum, fill = room_type)) +
  geom_boxplot() +
  labs(title = "Precio (log) por tipo de habitacion", x = "Tipo", y = "log(Precio EUR)") +
  theme_minimal() + theme(legend.position = "none")

ggplot(data, aes(x = day_type, y = log_realSum, fill = day_type)) +
  geom_boxplot() +
  labs(title = "Precio (log): entre semana vs fin de semana",
       x = "Tipo de dia", y = "log(Precio EUR)") +
  theme_minimal() + theme(legend.position = "none")


# =============================================================================
# 4. NUBES DE PUNTOS (requeridas por el enunciado)
# =============================================================================

vars_num <- c("dist", "metro_dist", "cleanliness_rating",
              "guest_satisfaction_overall", "bedrooms",
              "person_capacity", "attr_index", "rest_index")

vectorgraf <- list()
i <- 1
for (vari in vars_num) {
  a <- ggplot(data, aes_string(vari, "log_realSum")) +
    geom_point(shape = 1, color = "steelblue", alpha = 0.15, size = 0.4) +
    geom_smooth(method = "lm", color = "red", se = FALSE) +
    labs(title = paste("log_realSum vs", vari)) +
    theme_minimal()
  print(a)
  vectorgraf[[i]] <- a
  i <- i + 1
}

combinado <- wrap_plots(vectorgraf, ncol = 4, nrow = 2)
ggsave("nubes_de_puntos.pdf", combinado, width = 16, height = 8, dpi = 300)
plot.new()

# =============================================================================
# 5. ANALISIS DE CORRELACIONES
# =============================================================================

vars_cor <- c("log_realSum", "dist", "metro_dist", "cleanliness_rating",
              "guest_satisfaction_overall", "bedrooms",
              "person_capacity", "attr_index", "rest_index")

cor_matrix <- cor(data[, vars_cor], use = "complete.obs")
corrplot(cor_matrix, method = "color", type = "upper", tl.cex = 0.8,
         addCoef.col = "black", number.cex = 0.7,
         title = "Matriz de correlaciones")


# ****************************************
# VARIABLES CONTINUAS
# ****************************************

# Vemos unos gráficos con las variables más predictivas

lista1<-c("dist", "metro_dist", "cleanliness_rating",
          "guest_satisfaction_overall", "bedrooms",
          "person_capacity", "attr_index", "rest_index")

length(lista1)

vectorgraf<-list()
i=1
for (vari in lista1)
{
  a <- ggplot(data, aes_string(vari, vardep)) + 
    geom_point(shape = 1)+
    theme(legend.position = "none") 
  print(a)
  vectorgraf[[i]]<-a
  i=i+1
}

# =============================================================================
# 6. PREPARACION PARA MODELADO: DUMMIES
# =============================================================================

vardep    <- "log_realSum"
listconti <- c("person_capacity", "cleanliness_rating", "guest_satisfaction_overall",
               "bedrooms", "dist", "metro_dist", "attr_index", "rest_index")
listclass <- c("room_type", "host_is_superhost", "multi", "biz", "city", "day_type")

# =============================================================================
# 6b. FEATURE ENGINEERING GEOGRAFICO: zona_target
# =============================================================================
# lng y lat crudas son dificiles de usar directamente en el modelo:
# - La relacion con el precio no es lineal ni monotona
# - La regresion lineal no puede capturar patrones geograficos complejos
# - Sin embargo, ya tenemos dist y metro_dist que capturan accesibilidad
#
# Solucion: creamos una variable "zona" agrupando coordenadas redondeadas
# a 2 decimales (~1 km de precision) y aplicamos target encoding,
# exactamente como hace el profesor con city/statezip en house_price.
# Esto captura el efecto del barrio de forma continua e interpretable.

source("funcion target_encod_cont.R")

# Crear variable de zona geografica (lat y lng redondeados a 2 decimales)
data$zona <- paste0(round(data$lat, 2), "_", round(data$lng, 2))

cat("\nNumero de zonas geograficas unicas:", length(unique(data$zona)), "\n")

# Ver distribucion de observaciones por zona
frecu_zona <- as.data.frame(table(data$zona))
names(frecu_zona) <- c("zona", "frecuencia")
frecu_zona <- frecu_zona[order(-frecu_zona$frecuencia), ]
cat("Zonas con mas de 50 observaciones:", sum(frecu_zona$frecuencia >= 50), "\n")
cat("Zonas con menos de 10 observaciones:", sum(frecu_zona$frecuencia < 10), "\n")

# Target encoding de zona: sustituye cada zona por el precio medio
# Con correccion para zonas con pocas observaciones (m=50, alpha=0.5)
# -> zonas con pocas obs se aproximan a la media general
data <- target_encod_cont(data, "zona", "log_realSum", 50, 0.5, "zona_target")
data <- as.data.frame(data)

# Rank target encoding (como hace el profesor con statezip)
data$zona_rank <- rank(data$zona_target)

# Verificar correlacion con log_realSum
cat("\nCorrelacion zona_target con log_realSum:",
    cor(data$zona_target, data$log_realSum), "\n")
cat("Correlacion dist con log_realSum:",
    cor(data$dist, data$log_realSum), "\n")
# zona_target deberia tener mayor correlacion que dist sola

# Nube de puntos: zona_target vs log_realSum
ggplot(data, aes(x = zona_target, y = log_realSum)) +
  geom_point(shape = 1, color = "steelblue", alpha = 0.2, size = 0.5) +
  geom_smooth(method = "lm", color = "red", se = FALSE) +
  labs(title = "log_realSum vs zona_target (target encoding geografico)",
       x = "zona_target", y = "log(Precio EUR)") +
  theme_minimal()

# Una vez creada zona_target, eliminamos lng, lat y zona originales
data$lng  <- NULL
data$lat  <- NULL
data$zona <- NULL

# Aniadimos zona_target y zona_rank a listconti
listconti <- c(listconti, "zona_target", "zona_rank")

# Convertir a character para dummy.data.frame
data[listclass] <- lapply(data[listclass], as.character)

# Crear dummies
databis <- dummy.data.frame(data, listclass, sep = ".")

# Corregir nombres con espacios o caracteres raros
names(databis) <- gsub("[ /]", "_", names(databis))

dput(names(databis))

# Frecuencias de los niveles categoricos para preseleccion de dummies
frecu <- ldply(data[, listclass],
               function(x) t(rbind(names(table(x, useNA = "ifany")),
                                   table(x, useNA = "ifany"))))
names(frecu) <- c("variable", "nivel", "frecuencia")
frecu$frecuencia <- as.numeric(frecu$frecuencia)
frecu

# Eliminamos dummies con menos de 20 observaciones
frecu20 <- frecu[frecu$frecuencia < 20, ]
if (nrow(frecu20) > 0) {
  frecu20$dum <- paste(frecu20$variable, frecu20$nivel, sep = ".")
  listamal <- dput(frecu20$dum)
  databis[, listamal] <- NULL
} else {
  cat("No hay dummies con menos de 20 observaciones.\n")
}

# IMPORTANTE: verificar que es data frame
databis <- as.data.frame(databis)
str(databis)

# Prefiltro con Random Forest para intuicion de importancia de variables
set.seed(12345)
rf_prefiltro <- randomForest(as.formula(paste(vardep, "~.")),
                             data = databis, ntree = 200, importance = TRUE)
cosa <- data.frame(importance(rf_prefiltro))
cosa <- cosa[order(cosa[, 1], decreasing = TRUE), ]
dput(row.names(cosa))
cosa

# ESTANDARIZACIÓN DE TODAS LAS VARIABLES CONTINUAS

databis[, listconti] <- scale(databis[, listconti])


# ====
# 7. SELECCION DE VARIABLES
# =============================================================================
# Usamos la funcion comparar_modelos del profesor:
# STEPAIC, STEPBIC, STEPk, STEPrepAIC, STEPrepBIC (x2), RFE, MMPC (x3)
# Comparacion via CV repetida con boxplot y numero de variables encima

# Eliminar variables con %IncMSE negativo (anaden ruido segun RF)
vars_negativas <- row.names(cosa)[cosa$X.IncMSE < 0]
cat("Variables eliminadas por importancia negativa:", vars_negativas, "\n")

listado_prefiltro <- setdiff(names(databis), c(vars_negativas, vardep))
data_sel <- databis[, c(listado_prefiltro, vardep)]

result <- comparar_modelos(data_sel, vardep,
                           num_vars_rfe = 7, # 6
                           k_stepAIC    = 2,
                           k_general    = 24,
                           sinicio      = 12345,
                           sfinal       = 12385,
                           max_k_mmpc   = 3,
                           max_vars_rfe = 20, # 20
                           t1 = 0.003, t2 = 0.01, t3 = 0.05,
                           grupos  = 4,
                           semilla = 12345,
                           repe    = 50) # 20

result1<- comparar_modelos(data_sel, vardep) # Función rápida con valores predeterminados

union1  <- result1[[1]]
union1$error <- sqrt(union1$error)   # MSE -> RMSE
grafi1  <- result1[[2]]
print(grafi1)
modelos <- result1[[3]]

# Tabla resumen de seleccion
crear_tabla_modelos(union1, modelos)

# Tabla de presencia de variables
tabla <- crear_tabla_presencia(union1, modelos,
                               compacta      = TRUE,
                               rotar_nombres = TRUE,
                               tamaño_fuente = 9)
htmltools::save_html(tabla, "tabla_presencia_variables.html")

dput(names(modelos))

dput(modelos$STEPrepBIC2)
dput(modelos$MMPC003)

# VAMOS A MIRAR LOS MODELOS SIN RFE 

# 1. Filtramos todos los modelos EXCEPTO "RFE"
union1_zoom <- union1[union1$modelo != "RFE", ]

# 2. Eliminamos el nivel "RFE" de la memoria para que no salga el hueco
union1_zoom$modelo <- droplevels(union1_zoom$modelo)

# 3. Obtenemos el número de variables (n) para los modelos que quedan
# Buscamos en tu lista 'modelos' el número de elementos de cada modelo filtrado
n_vars_zoom <- sapply(modelos[levels(union1_zoom$modelo)], length)

# 4. Calculamos la posición 'y' para el texto (el máximo de cada caja)
posiciones_y <- aggregate(error ~ modelo, data = union1_zoom, max)$error

# 5. Dibujamos el Boxplot
boxplot(error ~ modelo, data = union1_zoom,
        col  = "lightblue", 
        xlab = "",
        main = "Comparativa de Error (Zoom: Sin RFE)",
        ylab = "Error",       
        las  = 2,           
        cex.axis = 0.8,
        ylim = c(min(union1_zoom$error), max(union1_zoom$error) * 1.1)) # Espacio para el n

# 6. Añadimos el número de variables (n) en rojo sobre cada caja
text(x = 1:length(n_vars_zoom),
     y = posiciones_y + (max(union1_zoom$error) * 0.02), 
     labels = n_vars_zoom,
     col = "red", 
     font = 2, 
     cex = 0.9)

# Opcional: Imprimir las medias de estos modelos para el informe
print(aggregate(error ~ modelo, data = union1_zoom, mean))


# =============================================================================
# 8. TUNEO DE LA RED NEURONAL
#    Se tunea por separado para cada set de variables candidato:
#    - STEPrepBIC2 (15 variables)
#    - MMPC003     (9 variables)
# =============================================================================

listconti_bic2 <- modelos$STEPrepBIC2   # 15 variables
listconti_mmpc <- modelos$MMPC003        # 9 variables

control_tuneo <- trainControl(method = "cv", number = 4, savePredictions = "all")

nnetgrid <- expand.grid(size  = c(3, 5, 10, 15, 20),
                        decay = c(0.001, 0.01, 0.1, 0.5),
                        bag   = FALSE)
listaiter <- c(50, 100, 200, 500, 1000, 2000)

# =============================================================================
# 8a. TUNEO CON STEPrepBIC2 (15 variables)
# =============================================================================

# Calculo de observaciones por parametro
cat("--- STEPrepBIC2: observaciones por parametro ---\n")
k_bic2 <- length(listconti_bic2)
for (h in c(3, 5, 10, 15, 20)) {
  params <- h * (k_bic2 + 1) + h + 1
  cat("Nodos:", h, "-> Parametros:", params,
      "-> Obs/param:", round(nrow(databis) / params), "\n")
}

data_bic2 <- as.data.frame(databis[, c(listconti_bic2, vardep)])

set.seed(123)
completo_bic2 <- data.frame()

for (iter in listaiter) {
  rednnet <- train(as.formula(paste(vardep, "~.")),
                   data      = data_bic2,
                   method    = "avNNet",
                   linout    = TRUE,
                   maxit     = iter,
                   trControl = control_tuneo,
                   repeats   = 5,
                   tuneGrid  = nnetgrid,
                   trace     = FALSE)
  rednnet$results$itera <- iter
  completo_bic2 <- rbind(completo_bic2, rednnet$results)
}

completo_bic2 <- completo_bic2[order(completo_bic2$RMSE), ]

# Grafico completo BIC2
ggplot(completo_bic2, aes(x = factor(itera), y = RMSE,
                          color = factor(decay), pch = factor(size))) +
  geom_point(position = position_dodge(width = 0.5), size = 3) +
  labs(title = "Tuneo red neuronal STEPrepBIC2 (15 vars): RMSE por iteraciones, decay y nodos",
       x = "Iteraciones", y = "RMSE") +
  theme_minimal()

# Zoom en size=5
completo_bic2_5 <- completo_bic2[completo_bic2$size == 5, ]
ggplot(completo_bic2_5, aes(x = factor(itera), y = RMSE, color = factor(decay))) +
  geom_point(position = position_dodge(width = 0.5), size = 3) +
  labs(title = "Tuneo STEPrepBIC2 (5 nodos): RMSE por iteraciones y decay",
       x = "Iteraciones", y = "RMSE") +
  theme_minimal()

# =============================================================================
# 8b. TUNEO CON MMPC003 (9 variables)
# =============================================================================

# Calculo de observaciones por parametro
cat("\n--- MMPC003: observaciones por parametro ---\n")
k_mmpc <- length(listconti_mmpc)
for (h in c(3, 5, 10, 15, 20)) {
  params <- h * (k_mmpc + 1) + h + 1
  cat("Nodos:", h, "-> Parametros:", params,
      "-> Obs/param:", round(nrow(databis) / params), "\n")
}

data_mmpc <- as.data.frame(databis[, c(listconti_mmpc, vardep)])

set.seed(123)
completo_mmpc <- data.frame()

for (iter in listaiter) {
  rednnet <- train(as.formula(paste(vardep, "~.")),
                   data      = data_mmpc,
                   method    = "avNNet",
                   linout    = TRUE,
                   maxit     = iter,
                   trControl = control_tuneo,
                   repeats   = 5,
                   tuneGrid  = nnetgrid,
                   trace     = FALSE)
  rednnet$results$itera <- iter
  completo_mmpc <- rbind(completo_mmpc, rednnet$results)
}

completo_mmpc <- completo_mmpc[order(completo_mmpc$RMSE), ]

# Grafico completo MMPC003
ggplot(completo_mmpc, aes(x = factor(itera), y = RMSE,
                          color = factor(decay), pch = factor(size))) +
  geom_point(position = position_dodge(width = 0.5), size = 3) +
  labs(title = "Tuneo red neuronal MMPC003 (9 vars): RMSE por iteraciones, decay y nodos",
       x = "Iteraciones", y = "RMSE") +
  theme_minimal()

# Zoom en size=5
completo_mmpc_5 <- completo_mmpc[completo_mmpc$size == 5, ]
ggplot(completo_mmpc_5, aes(x = factor(itera), y = RMSE, color = factor(decay))) +
  geom_point(position = position_dodge(width = 0.5), size = 3) +
  labs(title = "Tuneo MMPC003 (5 nodos): RMSE por iteraciones y decay",
       x = "Iteraciones", y = "RMSE") +
  theme_minimal()

# =============================================================================
# 8c. HIPERPARAMETROS ELEGIDOS
# =============================================================================
# Tras analizar los 4 graficos (2 por set de variables), se eligen los
# hiperparametros para cada red. En principio se usan los mismos para
# comparacion justa, pero se pueden ajustar de forma independiente si
# los graficos lo justifican.
#
# Criterios: zona estable de RMSE + proteccion contra sobreajuste
# (modelo mas sencillo ante diferencias pequenas)

size_elegido  <- 15     # ajustar segun graficos
decay_elegido <- 0.01   # ajustar segun graficos
itera_elegido <- 500   # ajustar segun graficos

cat("\nHiperparametros elegidos: size=", size_elegido,
    "| decay=", decay_elegido,
    "| itera=", itera_elegido, "\n")


# =============================================================================
# 9. COMPARACION RED NEURONAL vs REGRESION LINEAL
#    mediante CV repetida y boxplot (misma semilla y grupos para todos)
#
# Comparamos dos sets de variables candidatos:
#   - STEPrepBIC2 (15 variables): buen consenso entre metodos, ligeramente
#                                  mas parsimonioso que BIC1
#   - MMPC003     (9 variables):  modelo mas parsimonioso
#
# Para cada set probamos: regresion lineal + red con hiperparametros elegidos
# Hiperparametros elegidos en tuneo: size=5, decay=0.1, itera=500
# =============================================================================

listconti_bic2 <- modelos$STEPrepBIC2   # 15 variables
listconti_mmpc <- modelos$MMPC003        # 9 variables

# Mostramos las variables de cada set para referencia
cat("Variables STEPrepBIC2 (", length(listconti_bic2), "):\n")
dput(listconti_bic2)
cat("\nVariables MMPC003 (", length(listconti_mmpc), "):\n")
dput(listconti_mmpc)

# ---------------------------------------------------
# SET 1: STEPrepBIC2 - Regresion lineal
# ---------------------------------------------------
medias_reg_bic2 <- cruzadalin(data      = databis,
                              vardep    = vardep,
                              listconti = listconti_bic2,
                              listclass = c(""),
                              grupos    = 4,
                              sinicio   = 12345,
                              repe      = 50)
medias_reg_bic2$modelo <- "Reg-BIC2"

# ---------------------------------------------------
# SET 1: STEPrepBIC2 - Red neuronal (hiperparametros elegidos en tuneo)
# size=5, decay=0.1, itera=500: zona estable del grafico de tuneo
# ---------------------------------------------------
medias_red_bic2 <- cruzadaavnnet(data         = databis,
                                 vardep       = vardep,
                                 listconti    = listconti_bic2,
                                 listclass    = c(""),
                                 grupos       = 4,
                                 sinicio      = 12345,
                                 repe         = 50,
                                 repeticiones = 5,
                                 itera        = 500,
                                 size         = 5,
                                 decay        = 0.1)
medias_red_bic2$modelo <- "Red-BIC2-5n-0.1d-500i"

# ---------------------------------------------------
# SET 2: MMPC003 - Regresion lineal
# ---------------------------------------------------
medias_reg_mmpc <- cruzadalin(data      = databis,
                              vardep    = vardep,
                              listconti = listconti_mmpc,
                              listclass = c(""),
                              grupos    = 4,
                              sinicio   = 12345,
                              repe      = 50)
medias_reg_mmpc$modelo <- "Reg-MMPC003"

# ---------------------------------------------------
# SET 2: MMPC003 - Red neuronal (mismos hiperparametros para comparacion justa)
# ---------------------------------------------------
medias_red_mmpc <- cruzadaavnnet(data         = databis,
                                 vardep       = vardep,
                                 listconti    = listconti_mmpc,
                                 listclass    = c(""),
                                 grupos       = 4,
                                 sinicio      = 12345,
                                 repe         = 50,
                                 repeticiones = 5,
                                 itera        = 500,
                                 size         = 5,
                                 decay        = 0.1)
medias_red_mmpc$modelo <- "Red-MMPC003-5n-0.1d-500i"

# ---------------------------------------------------
# Union de todos los modelos: seleccion de variables + redes + regresiones
# ---------------------------------------------------
union2 <- rbind(union1,
                medias_reg_bic2, medias_red_bic2,
                medias_reg_mmpc, medias_red_mmpc)
union2$error <- sqrt(union2$error)  # RMSE

# Orden para el boxplot
orden_final <- c(as.character(unique(union1$modelo)),
                 "Reg-BIC2", "Red-BIC2-5n-0.1d-500i",
                 "Reg-MMPC003", "Red-MMPC003-5n-0.1d-500i")

listas_conti_todas <- c(
  lapply(names(modelos), function(m) modelos[[m]]),
  list(listconti_bic2, listconti_bic2,
       listconti_mmpc, listconti_mmpc)
)
n_vars_todas <- sapply(listas_conti_todas, length)

union2$modelo <- factor(union2$modelo, levels = orden_final)
max_error <- max(union2$error)

par(cex.axis = 0.8, las = 2)
boxplot(error ~ modelo, data = union2,
        col  = c(rep("lightgreen", length(unique(union1$modelo))),
                 "lightyellow", "lightblue",
                 "lightyellow", "lightblue"),
        xlab = "",
        ylim = c(min(union2$error), max_error * 1.12),
        main = "Comparacion modelos: RMSE por CV repetida (4 grupos, 50 repeticiones)")

text(x      = 1:length(n_vars_todas),
     y      = aggregate(error ~ modelo, union2, max)$error + 0.003,
     labels = n_vars_todas,
     col    = "red", font = 2, cex = 1)

legend("topright", legend = c("Seleccion variables", "Regresion lineal", "Red neuronal"),
       fill = c("lightgreen", "lightyellow", "lightblue"), cex = 0.8)

# ---------------------------------------------------
# Zoom: solo los 4 modelos finales para ver mejor la comparacion
# ---------------------------------------------------
union3 <- rbind(medias_reg_bic1, medias_red_bic1,
                medias_reg_mmpc, medias_red_mmpc)
union3$error <- sqrt(union3$error)
union3$modelo <- factor(union3$modelo,
                        levels = c("Reg-BIC1", "Red-BIC1-5n-0.1d-500i",
                                   "Reg-MMPC003", "Red-MMPC003-5n-0.1d-500i"))

par(cex.axis = 0.8, las = 2)
boxplot(error ~ modelo, data = union3,
        col  = c("lightyellow", "lightblue", "lightyellow", "lightblue"),
        xlab = "",
        main = "Comparacion final: Regresion vs Red Neuronal")

# Numero de variables encima
n_vars_zoom <- c(length(listconti_bic1), length(listconti_bic1),
                 length(listconti_mmpc), length(listconti_mmpc))
text(x      = 1:4,
     y      = aggregate(error ~ modelo, union3, max)$error + 0.001,
     labels = n_vars_zoom,
     col    = "red", font = 2, cex = 1)


# =============================================================================
# 10. MODELO FINAL: TABLA DE REGRESION E INTERPRETACION
# =============================================================================
# Tras comparar los boxplots, elegimos el set de variables ganador.
# Cambia listconti_final al set que haya dado menor error en el boxplot:
#   - Si gana BIC1:  listconti_final <- listconti_bic1
#   - Si gana MMPC:  listconti_final <- listconti_mmpc

listconti_final <- listconti_bic1   # <-- ajustar segun resultados del boxplot

# Usamos databis SIN escalar para que los coeficientes sean interpretables
# La variable dependiente es log_realSum -> coeficientes = cambio aproximado
# en log-precio, interpretables como cambios porcentuales en el precio original

formula_final <- as.formula(paste(vardep, "~", paste(listconti_final, collapse = "+")))
regre_final   <- lm(formula_final, data = databis)
summary(regre_final)
Anova(regre_final)

# Interpretacion esperada de signos (a comentar con resultados reales):
# dist              -> negativo: mas lejos del centro, precio mas bajo
# bedrooms          -> positivo: mas habitaciones, mas caro
# room_type.Entire  -> positivo: piso completo es mas caro que habitacion compartida
# city.london       -> positivo: Londres es la ciudad mas cara
# host_is_superhost -> positivo: superhost justifica mayor precio
# cleanliness_rating -> positivo: mejor limpieza, mayor precio
# is_weekend        -> positivo o negativo segun ciudad


# =============================================================================
# 11. ESTIMACION FINAL DEL ERROR CON EL MODELO ELEGIDO
# =============================================================================

control_final <- trainControl(method  = "repeatedcv",
                              number  = 4,
                              repeats = 50,
                              savePredictions = "all")

# Regresion final
set.seed(123)
reg_final <- train(formula_final, data = databis,
                   method    = "lm",
                   trControl = control_final)
reg_final

resultado_reg <- reg_final$pred
resultado_reg$errormae <- abs(resultado_reg$pred - resultado_reg$obs)
cat("MAE Regresion (en log-precio):", mean(resultado_reg$errormae), "\n")
cat("SD MAE Regresion:", sd(resultado_reg$errormae), "\n")
hist(resultado_reg$errormae, main = "Error absoluto - Regresion")

# Red neuronal final
set.seed(123)
nnetgrid_final <- expand.grid(size  = size_elegido,
                              decay = decay_elegido,
                              bag   = FALSE)

red_final <- train(formula_final, data = databis,
                   method    = "avNNet",
                   linout    = TRUE,
                   maxit     = itera_elegido,
                   trControl = control_final,
                   repeats   = 5,
                   tuneGrid  = nnetgrid_final,
                   trace     = FALSE)
red_final

resultado_red <- red_final$pred
resultado_red$errormae <- abs(resultado_red$pred - resultado_red$obs)
cat("MAE Red neuronal (en log-precio):", mean(resultado_red$errormae), "\n")
cat("SD MAE Red neuronal:", sd(resultado_red$errormae), "\n")
hist(resultado_red$errormae, main = "Error absoluto - Red neuronal")

# Comparacion con prediccion base (media)
resultado_red$errormedia <- abs(mean(databis[[vardep]]) - resultado_red$obs)
cat("MAE prediccion base (media):", mean(resultado_red$errormedia), "\n")

hist(resultado_red$errormedia, main = "Error absoluto - Prediccion base (media)")

