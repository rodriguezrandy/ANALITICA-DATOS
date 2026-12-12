# Diccionario de datos y metodología del pronóstico

## Fuente de datos
Datos abiertos de atenciones del Seguro Integral de Salud (SIS), Perú. Se guardan en MinIO, bucket `brayan`,
prefijo `Clase_28_11/`, como archivos zip `OPENDATA_DS_01_<año>[_<semestre>]_ATENCIONES_0.zip` que contienen un CSV.
Cubren de 2017 a 2025. Cada archivo pesa entre 33 y 130 MiB comprimido y varios cientos de MiB descomprimido.

## Columnas del CSV original
AÑO, MES, REGION, PROVINCIA, UBIGEO_DISTRITO, DISTRITO, COD_UNIDAD_EJECUTORA, DESC_UNIDAD_EJECUTORA, COD_IPRESS,
IPRESS, NIVEL_EESS, PLAN_SEGURO, COD_SERVICIO, DESC_SERVICIO, SEXO, GRUPO_EDAD y ATENCIONES.
La variable objetivo es ATENCIONES: número de atenciones registradas en esa combinación de columnas.

## Qué es una serie
Una serie de tiempo es la combinación de una región y un nivel de establecimiento, escrita como `REGION|NIVEL`,
por ejemplo `AREQUIPA|II`. Hay unas 70 series. Los niveles son 0, I, II y III: el nivel I corresponde a la atención
primaria (postas y centros de salud) y los niveles II y III a hospitales de mayor complejidad.
Los nombres de región se normalizan: mayúsculas y sin tildes (ÁNCASH pasa a ANCASH).

## Dimensiones adicionales y estadísticos (cubo de análisis)
Además de la serie por región y nivel que alimenta al modelo, la ingesta construye un cubo con las dimensiones sexo,
grupo de edad, servicio, plan de seguro y provincia, cada una cruzada con periodo, región y nivel. El cubo sirve para
análisis descriptivo y no entra al modelo de pronóstico. La herramienta de consulta histórica calcula:
- Participación porcentual: qué parte del total aporta cada categoría (por ejemplo, mujeres frente a hombres).
- Variación anual: cambio porcentual de un año respecto del anterior.
- CAGR: tasa de crecimiento anual compuesta entre el primer y el último año completo.
- Concentración top 3: porcentaje del total que suman las tres categorías mayores.
- Índice estacional: promedio de cada mes del año dividido por el promedio general, por cien. Un valor de 100
  es un mes promedio y uno de 120 es un mes con 20 % más demanda que el promedio.
Los años con meses incompletos se advierten, porque su variación anual no es comparable con un año completo.

## Preprocesamiento
Se agregan las atenciones por mes. Los meses sin registros se completan con cero. Si el último mes está incompleto
(menos del 60 % de la mediana reciente) se descarta. Los valores atípicos se recortan con el criterio IQR por serie.

## Variables del modelo
Rezagos del valor mensual (1, 2, 3, 6 y 12 meses), medias móviles, mes del año y estacionalidad (seno y coseno),
región y nivel como categorías. Los rezagos se calculan sin fuga de información: nunca se usa el futuro.

## Evaluación
Métrica principal: WAPE (error absoluto ponderado, suma de errores absolutos entre suma de valores reales).
Un WAPE de 0,05 significa un error de 5 % del volumen total. Se compara con dos referencias: naive (repetir el
mes anterior) y seasonal naive (repetir el mismo mes del año anterior). Un modelo solo se promueve a champion si
mejora la métrica del champion actual.

## Optimización de recursos
Dado un número de profesionales y una productividad (atenciones por mes por profesional), un modelo de programación
lineal entera reparte los profesionales entre series para minimizar la demanda no cubierta ponderada por nivel.
La productividad por defecto (600 atenciones por mes) es un supuesto del proyecto y debe ajustarse con datos reales.
