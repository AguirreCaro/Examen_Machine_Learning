"""Modelo final del proyecto (Iteración 8), en un archivo aparte para poder usarlo fuera del notebook.

Es el mismo código de las iteraciones 6 a 8: 50% LightGBM + 50% regresión Ridge sobre las
palabras del título y del álbum, entrenados sin los ceros dudosos. No usa el nombre del artista.
"""
import re

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.sparse import hstack
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import VotingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

RANDOM_STATE = 42

CATEGORICAS = ["track_genre", "key", "mode", "time_signature"]
NUMERICAS = ["duration_ms", "explicit", "danceability", "energy", "loudness", "speechiness",
             "acousticness", "instrumentalness", "liveness", "valence", "tempo"]
AUDIO = ["duration_ms", "danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]
PATRONES = {"remix": r"remix|\bmix\b", "en_vivo": r"\blive\b|en vivo|ao vivo", "remaster": r"remaster",
            "colaboracion": r"feat\.|\(with ", "version": r"version|\bedit\b", "acustico": r"acoustic|acústic"}
FORMATO = ["palabras_titulo", "largo_album", "parentesis", "guion", "numeros", "mayusculas",
           "no_latino", "con_tilde", "recopilatorio"]
EXTRA = ["n_artistas", "largo_titulo", "es_single"] + list(PATRONES) + FORMATO

NAVIDAD = r"christmas|xmas|santa|navidad|holiday|jingle|merry|noel|natal|weihnacht"
QUITAR = NAVIDAD + r"|\d+"


# ---------------------------------------------------------------- preparación de las canciones
def formato_del_texto(d):
    t, a = d["track_name"], d["album_name"]
    f = pd.DataFrame(index=d.index)
    f["palabras_titulo"] = t.str.split().str.len()
    f["largo_album"] = a.str.len()
    f["parentesis"] = t.str.contains(r"[\(\[]").astype(int)
    f["guion"] = t.str.contains(" - ", regex=False).astype(int)
    f["numeros"] = t.str.contains(r"\d").astype(int)
    f["mayusculas"] = t.str.count(r"[A-Z]") / t.str.len().clip(lower=1)
    f["no_latino"] = t.str.contains(r"[Ͱ-࿿぀-ヿ㐀-鿿가-힯]").astype(int)
    f["con_tilde"] = t.str.contains(r"[À-ÿ]").astype(int)
    f["recopilatorio"] = a.str.lower().str.contains(
        r"greatest hits|best of|hits|playlist|vol\.|compilation|top \d+|collection").astype(int)
    return f


def preparar_canciones(canciones):
    """Convierte canciones con las columnas originales del archivo en las que usa el modelo.
    No usa popularity. De 'artists' solo se cuenta cuántos son (separados por ';')."""
    base = canciones[CATEGORICAS + NUMERICAS].copy()
    base["duration_ms"] = np.log1p(base["duration_ms"])
    base["explicit"] = base["explicit"].astype(int)
    for c in CATEGORICAS:
        base[c] = base[c].astype(str)

    titulo = canciones["track_name"].str.lower()
    album = canciones["album_name"].str.lower()
    marcas = pd.DataFrame(index=canciones.index)
    marcas["n_artistas"] = canciones["artists"].str.count(";") + 1
    marcas["largo_titulo"] = canciones["track_name"].str.len()
    marcas["es_single"] = (titulo == album).astype(int)
    for nombre, patron in PATRONES.items():
        marcas[nombre] = titulo.str.contains(patron, regex=True).astype(int)

    clave = (canciones["artists"] + "||" + canciones["track_name"]).str.lower().rename("cancion")
    return pd.concat([base, marcas, formato_del_texto(canciones),
                      canciones[["track_name", "album_name"]], clave], axis=1)


# ---------------------------------------------------------------- piezas del modelo
class AudioRelativoAlGenero(BaseEstimator, TransformerMixin):
    """Diferencia de cada canción con el promedio de su género, en desviaciones estándar."""
    def fit(self, X, y=None):
        g = X.groupby("track_genre")[AUDIO]
        self.media_, self.desv_ = g.mean(), g.std()
        return self

    def transform(self, X):
        media = self.media_.reindex(X["track_genre"]).to_numpy()
        desv = self.desv_.reindex(X["track_genre"]).to_numpy()
        return np.nan_to_num((X[AUDIO].to_numpy() - media) / (desv + 1e-9))


class PalabrasDelTitulo(BaseEstimator, TransformerMixin):
    """TF-IDF de fragmentos de letras del título y del álbum, resumido con SVD. No usa popularity."""
    def __init__(self, componentes=40):
        self.componentes = componentes

    def _textos(self, X):
        return [X[c].str.lower().str.replace(QUITAR, " ", regex=True) for c in ("track_name", "album_name")]

    def fit_transform(self, X, y=None):
        self.vectores_ = [TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=20,
                                          max_features=20000, sublinear_tf=True) for _ in range(2)]
        matriz = hstack([v.fit_transform(t) for v, t in zip(self.vectores_, self._textos(X))]).tocsr()
        self.svd_ = TruncatedSVD(self.componentes, random_state=RANDOM_STATE, n_iter=4)
        return self.svd_.fit_transform(matriz)

    def fit(self, X, y=None):
        self.fit_transform(X)
        return self

    def transform(self, X):
        matriz = hstack([v.transform(t) for v, t in zip(self.vectores_, self._textos(X))]).tocsr()
        return self.svd_.transform(matriz)


class SinCerosDudosos(RegressorMixin, BaseEstimator):
    """Entrena sin las filas con popularity 0 cuya canción tiene popularity mayor a 0
    en otra fila del mismo entrenamiento. Al predecir no quita nada."""
    def __init__(self, modelo):
        self.modelo = modelo

    def fit(self, X, y):
        maxima = y.groupby(X["cancion"]).transform("max")
        usar = ~((y == 0) & (maxima > 0)).to_numpy()
        self.modelo_ = clone(self.modelo).fit(X[usar], y[usar])
        return self

    def predict(self, X):
        return self.modelo_.predict(X)


def quitar(texto):
    return re.sub(QUITAR, " ", texto.lower())


class RidgeAcotado(Ridge):
    """Ridge que mantiene las predicciones entre 0 y 100."""
    def predict(self, X):
        return np.clip(super().predict(X), 0, 100)


def _arboles():
    lgbm = LGBMRegressor(n_estimators=1500, num_leaves=255, learning_rate=0.02, min_child_samples=20,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=20,
                         random_state=RANDOM_STATE, verbose=-1)
    partes = [("categoricas", TargetEncoder(smooth="auto", target_type="continuous",
                                            random_state=RANDOM_STATE), CATEGORICAS),
              ("numericas", StandardScaler(), NUMERICAS + EXTRA),
              ("relativo", AudioRelativoAlGenero(), ["track_genre"] + AUDIO),
              ("palabras", PalabrasDelTitulo(40), ["track_name", "album_name"])]
    return Pipeline([("preprocesamiento", ColumnTransformer(partes)), ("modelo", lgbm)])


def _lineal(alpha=8):
    partes = []
    for col in ("track_name", "album_name"):
        partes.append((col + "_palabras", TfidfVectorizer(preprocessor=quitar, ngram_range=(1, 2),
                                                          min_df=3, sublinear_tf=True), col))
        partes.append((col + "_letras", TfidfVectorizer(preprocessor=quitar, analyzer="char_wb", ngram_range=(3, 5),
                                                        min_df=5, max_features=100000, sublinear_tf=True), col))
    partes += [("genero", OneHotEncoder(handle_unknown="ignore"), ["track_genre"]),
               ("tecnicas", OneHotEncoder(handle_unknown="ignore"), ["key", "mode", "time_signature"]),
               ("numericas", StandardScaler(), NUMERICAS + EXTRA),
               ("relativo", AudioRelativoAlGenero(), ["track_genre"] + AUDIO)]
    pesos = {"genero": 3.0, "tecnicas": 0.3, "numericas": 0.3, "relativo": 0.3}
    return Pipeline([
        ("preprocesamiento", ColumnTransformer(partes, transformer_weights=pesos, sparse_threshold=1.0)),
        ("modelo", RidgeAcotado(alpha=alpha, solver="sparse_cg"))])


def crear_modelo():
    """El modelo de la Iteración 8, sin entrenar."""
    return SinCerosDudosos(VotingRegressor([("lgb", _arboles()), ("lineal", _lineal())], weights=[0.5, 0.5]))


def predecir(modelo, canciones):
    """Popularidad estimada (0 a 100) para canciones con las columnas originales del archivo."""
    return np.clip(modelo.predict(preparar_canciones(canciones)), 0, 100)
