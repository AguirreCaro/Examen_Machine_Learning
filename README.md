# Predicción de la popularidad de canciones de Spotify

Examen de Machine Learning, siguiendo la metodología CRISP-DM.

**Integrantes:** Antonella Aedo, Benjamín Díaz y Carolina Aguirre

## Contenido

| Archivo | Descripción |
|---|---|
| `Examen_AedoAntonella_AguirreCarolina_DiazBenjamin.ipynb` | Notebook con las fases de CRISP-DM |
| `Examen_AedoAntonella_AguirreCarolina_DiazBenjamin.pptx` | Presentación |
| `Spotify_Tracks_Dataset.csv` | Datos |
| `app_streamlit/` | Aplicación para la fase de despliegue |

## Resultado

El modelo final (Iteración 8) combina LightGBM y una regresión Ridge sobre las palabras del título y del álbum, sin usar el nombre del artista. En canciones de álbum nuevo obtiene un MAE de 9,44, un RMSE de 12,76 y un R² de 0,54.

## Aplicación

```
pip install -r app_streamlit/requirements.txt
streamlit run app_streamlit/app.py
```

## Notebook

Además de lo anterior, usa `matplotlib`, `xgboost`, `catboost` y Jupyter:

```
pip install matplotlib xgboost catboost notebook
```

Ejecutarlo completo puede tardar varias horas; ya está guardado con sus resultados.
