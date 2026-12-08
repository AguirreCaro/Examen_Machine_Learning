"""Entrena el modelo final y guarda lo que necesita la aplicación.

Uso:  python entrenar_modelo.py ruta/a/Spotify_Tracks_Dataset.csv
Crea: modelo_final.joblib, generos.csv y ejemplos.csv (en esta misma carpeta).
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from modelo_spotify import AUDIO, RANDOM_STATE, crear_modelo, predecir, preparar_canciones

CARPETA = Path(__file__).resolve().parent


def main(ruta_csv):
    datos = pd.read_csv(ruta_csv).dropna()

    # Misma división del notebook (Iteraciones 5 a 8): por artista principal
    artista_principal = datos["artists"].str.split(";").str[0]
    division = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    idx_tr, idx_te = next(division.split(datos, datos["popularity"], groups=artista_principal))
    entrenamiento, prueba = datos.iloc[idx_tr], datos.iloc[idx_te]

    print(f"Entrenando con {len(entrenamiento):,} filas (tarda unos minutos)...", flush=True)
    modelo = crear_modelo().fit(preparar_canciones(entrenamiento), entrenamiento["popularity"])

    # Comprobación: resultados en las canciones de prueba de álbum nuevo
    album_nuevo = prueba[~prueba["album_name"].isin(set(entrenamiento["album_name"]))]
    pred = modelo.predict(preparar_canciones(album_nuevo))
    real = album_nuevo["popularity"]
    print(f"Álbum nuevo ({len(album_nuevo):,} filas): MAE {mean_absolute_error(real, pred):.2f} | "
          f"RMSE {np.sqrt(mean_squared_error(real, pred)):.2f} | R2 {r2_score(real, pred):.3f}")

    joblib.dump(modelo, CARPETA / "modelo_final.joblib", compress=3)

    # Valores típicos de cada género, para rellenar el formulario
    g = datos.groupby("track_genre")
    generos = g[AUDIO].median()
    for c in ("key", "mode", "time_signature"):
        generos[c] = g[c].agg(lambda s: s.mode().iloc[0])
    generos["popularidad_media"] = entrenamiento.groupby("track_genre")["popularity"].mean()
    generos.to_csv(CARPETA / "generos.csv")

    # Canciones de prueba (el modelo no las vio) para usarlas como ejemplo
    ejemplos = album_nuevo.sample(6, random_state=RANDOM_STATE)
    otras = (album_nuevo.drop(ejemplos.index).drop_duplicates("track_id")
             .drop_duplicates("track_genre").sample(20, random_state=RANDOM_STATE))
    ejemplos = pd.concat([ejemplos, otras]).drop(columns="Unnamed: 0")
    ejemplos.to_csv(CARPETA / "ejemplos.csv", index=False)
    print("\nPrimeros 6 ejemplos (real -> predicha):")
    for fila, p in zip(ejemplos.head(6).itertuples(), predecir(modelo, ejemplos.head(6))):
        print(f"  {fila.track_name[:35]:35s} {fila.popularity:3d} -> {p:.1f}")
    print("\nListo. Ahora ejecuta:  streamlit run app.py")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else CARPETA.parent / "Spotify_Tracks_Dataset.csv")
