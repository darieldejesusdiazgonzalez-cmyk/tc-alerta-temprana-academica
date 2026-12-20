# Sistema inteligente de apoyo a la decisión: alerta temprana de riesgo académico

Autor: Dariel de Jesús Díaz González - Grupo 1401 (Facultad de Tecnologías Libres, Universidad de las Ciencias Informáticas).
Datos: UCI *Student Performance* (Cortez y Silva, 2008; DOI 10.24432/C5TG7T; CC BY 4.0). Si `data/student-por.csv` y `data/student-mat.csv` no existen, `src/data.py` descarga el zip de UCI automáticamente; también puedes colocar ahí los CSV manualmente.

Arquitectura: **AG (selección de atributos) -> Pipeline ML (RF / SVM / LogReg) -> Sistema difuso Mamdani (recomendación)**.

## Ejecución
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir -p results
python -m src.experiment --subject por --quick     # prueba rápida
python -m src.experiment --subject por             # escenario A (sin G1/G2), lengua portuguesa
python -m src.experiment --subject mat             # matemáticas
python -m src.experiment --subject por --with-grades --no-ga   # escenario B
python -m src.robust --subject por                 # validación externa repetida 5x5 (AG y umbral anidados, ~3 min)
```
Salidas en `results/` (`modelos_*.csv`, `ga_hist_*.csv`, `recomendaciones_*.csv`, `resumen_*.json`, `robusto_*.csv`). Cada ejecución completa con AG tarda ~2 minutos.

## Módulos
- `src/data.py`, `src/models.py`: Módulo 1 (preprocesamiento y comparación con CV).
- `src/fuzzy.py`: Módulo 2 (scikit-fuzzy). `src/fuzzy_np.py` es una implementación NumPy equivalente usada como verificación si scikit-fuzzy no está instalado: `experiment.py` la usa automáticamente (el campo `fuzzy_backend` del JSON lo indica).
- `src/ga.py`: Módulo 3 (AG propio).
- `src/experiment.py`: orquesta todo con partición 80/20 estratificada (semilla 42). `src/robust.py`: validación externa repetida.

## Resultados (escenario A, sin G1/G2)
Partición 80/20 (prueba): portugués, reg. logística, umbral 0.55: F1 0.483, AUC 0.760; matemáticas: F1 0.500, AUC 0.649. Validación externa repetida 5x5: F1 0.42-0.45 (portugués) y 0.51-0.52 (matemáticas); el AG anidado no mejora el F1. Detalles en el informe.

## Uso de IA
Declarado en el informe (asistente Perplexity: diseño, código, ejecución de experimentos, borrador del informe y guion).
