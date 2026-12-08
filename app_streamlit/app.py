"""Aplicación de despliegue (Fase 6): ingresar los datos de una canción y predecir su popularidad.

Ejecutar:  streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from modelo_spotify import predecir

CARPETA = Path(__file__).resolve().parent
PROPIA = "Escribir mis propios datos"
NOTAS = ["Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]
DESLIZADORES = {
    "danceability": ("Bailabilidad (danceability)", "Qué tan fácil es bailarla"),
    "energy": ("Energía (energy)", "Intensidad y actividad"),
    "valence": ("Positividad (valence)", "Cercano a 1 suena alegre; cercano a 0, triste"),
    "acousticness": ("Acústica (acousticness)", "Qué tan probable es que sea acústica"),
    "instrumentalness": ("Instrumental (instrumentalness)", "Cercano a 1 casi no tiene voz"),
    "speechiness": ("Palabra hablada (speechiness)", "Cuánto habla en vez de cantar"),
    "liveness": ("En vivo (liveness)", "Qué tan probable es que tenga público"),
}

st.set_page_config(page_title="Popularidad de canciones", page_icon="🎵", layout="wide")


@st.cache_resource(show_spinner="Cargando el modelo...")
def cargar_modelo():
    return joblib.load(CARPETA / "modelo_final.joblib")


@st.cache_data
def cargar_tablas():
    generos = pd.read_csv(CARPETA / "generos.csv").set_index("track_genre")
    ejemplos = pd.read_csv(CARPETA / "ejemplos.csv")
    return generos, ejemplos


if not (CARPETA / "modelo_final.joblib").exists():
    st.error("Falta el archivo modelo_final.joblib. Ejecuta primero: python entrenar_modelo.py Spotify_Tracks_Dataset.csv")
    st.stop()

modelo = cargar_modelo()
generos, ejemplos = cargar_tablas()
etiquetas = [f"{f.track_name[:45]}  ·  {f.track_genre}" for f in ejemplos.itertuples()]


# ---------------------------------------------------------------- relleno del formulario
def poner_audio(valores):
    """Carga en el formulario las características de audio de una canción o de un género."""
    s = st.session_state
    s["exactos"] = {c: float(valores[c]) for c in list(DESLIZADORES) + ["loudness", "tempo", "duration_ms"]}
    for c in DESLIZADORES:
        s[c] = float(round(valores[c], 3))
    s["loudness"] = float(round(min(max(valores["loudness"], -50.0), 5.0), 1))
    s["tempo"] = int(round(min(max(valores["tempo"], 0), 250)))
    s["key"] = int(valores["key"])
    s["mode"] = int(valores["mode"])
    s["time_signature"] = int(valores["time_signature"])
    segundos = int(round(valores["duration_ms"] / 1000))
    s["minutos"], s["segundos"] = divmod(segundos, 60)


def valor(columna, margen):
    """Si el usuario no movió el control, usa el valor exacto; si lo cambió, el que eligió."""
    s = st.session_state
    exacto, elegido = s["exactos"][columna], s[columna]
    return exacto if abs(elegido - exacto) <= margen else elegido


def duracion_ms():
    s = st.session_state
    elegida = (s["minutos"] * 60 + s["segundos"]) * 1000
    exacta = s["exactos"]["duration_ms"]
    return exacta if abs(elegida - exacta) <= 500 else elegida


def al_cambiar_genero():
    poner_audio(generos.loc[st.session_state["genero"]])


def al_elegir_ejemplo():
    s = st.session_state
    if s["ejemplo"] == PROPIA:
        s["titulo"], s["album"], s["es_single"] = "", "", False
        al_cambiar_genero()
        return
    f = ejemplos.iloc[etiquetas.index(s["ejemplo"])]
    s["titulo"], s["album"] = f["track_name"], f["album_name"]
    s["es_single"] = f["track_name"].lower() == f["album_name"].lower()
    s["genero"] = f["track_genre"]
    s["n_artistas"] = f["artists"].count(";") + 1
    s["explicita"] = bool(f["explicit"])
    poner_audio(f)


if "genero" not in st.session_state:
    st.session_state.update(genero="pop", titulo="", album="", es_single=False, n_artistas=1, explicita=False)
    poner_audio(generos.loc["pop"])

# ---------------------------------------------------------------- pantalla
st.title("🎵 ¿Qué tan popular será una canción?")
st.write("Modelo final del proyecto (Iteración 8). **No usa el nombre del artista**, "
         "así que sirve también para artistas nuevos.")

st.selectbox("Probar con una canción de prueba (el modelo no la vio al entrenar)",
             [PROPIA] + etiquetas, key="ejemplo", on_change=al_elegir_ejemplo)

izquierda, derecha = st.columns(2, gap="large")
with izquierda:
    st.subheader("Datos de la canción")
    st.text_input("Título", key="titulo", placeholder="Ej.: Luces de la ciudad",
                  help="Si tiene colaboración, escríbela en el título: (feat. ...)")
    st.checkbox("Es un single (el álbum se llama igual que la canción)", key="es_single")
    if not st.session_state["es_single"]:
        st.text_input("Nombre del álbum", key="album", placeholder="Ej.: Noches de verano")
    st.selectbox("Género", list(generos.index), key="genero", on_change=al_cambiar_genero)
    st.number_input("Cantidad de artistas", min_value=1, max_value=40, step=1, key="n_artistas")
    c1, c2 = st.columns(2)
    c1.number_input("Duración: minutos", min_value=0, max_value=90, step=1, key="minutos")
    c2.number_input("Segundos", min_value=0, max_value=59, step=1, key="segundos")
    st.checkbox("Letra explícita", key="explicita")

with derecha:
    st.subheader("Características de audio")
    st.caption("Se llenan solas con el ejemplo o con lo típico del género. Cámbialas si las conoces.")
    for columna, (nombre, ayuda) in DESLIZADORES.items():
        st.slider(nombre, 0.0, 1.0, step=0.001, format="%.3f", key=columna, help=ayuda)
    with st.expander("Datos técnicos"):
        st.slider("Volumen en decibeles (loudness)", -50.0, 5.0, step=0.1, key="loudness")
        st.slider("Tempo en pulsos por minuto", 0, 250, key="tempo")
        st.selectbox("Tonalidad (key)", list(range(12)), format_func=lambda k: NOTAS[k], key="key")
        st.selectbox("Modo (mode)", [1, 0], format_func=lambda m: "Mayor" if m == 1 else "Menor", key="mode")
        st.selectbox("Compás (time_signature)", [0, 1, 3, 4, 5], key="time_signature")

st.divider()
if st.button("Predecir popularidad", type="primary", use_container_width=True):
    s = st.session_state
    titulo = s["titulo"].strip()
    album = titulo if s["es_single"] else s.get("album", "").strip()
    if not titulo or not album:
        st.warning("Escribe el título y el nombre del álbum (o marca que es un single).")
        st.stop()

    cancion = pd.DataFrame([{
        "track_name": titulo, "album_name": album,
        "artists": ";".join(["artista"] * int(s["n_artistas"])),   # solo importa cuántos son
        "track_genre": s["genero"], "explicit": s["explicita"],
        "duration_ms": duracion_ms(),
        "key": s["key"], "mode": s["mode"], "time_signature": s["time_signature"],
        "loudness": valor("loudness", 0.0501), "tempo": valor("tempo", 0.501),
        **{c: valor(c, 0.00051) for c in DESLIZADORES},
    }])
    prediccion = float(predecir(modelo, cancion)[0])
    media_genero = float(generos.loc[s["genero"], "popularidad_media"])

    st.subheader("Resultado")
    a, b, c = st.columns(3)
    a.metric("Popularidad estimada (0 a 100)", f"{prediccion:.1f}")
    b.metric(f"Promedio del género {s['genero']}", f"{media_genero:.1f}")
    b.caption(f"Esta canción queda {abs(prediccion - media_genero):.1f} puntos "
              f"{'sobre' if prediccion >= media_genero else 'bajo'} ese promedio.")
    if s["ejemplo"] != PROPIA:
        f = ejemplos.iloc[etiquetas.index(s["ejemplo"])]
        original = float(predecir(modelo, ejemplos.iloc[[etiquetas.index(s["ejemplo"])]])[0])
        if abs(original - prediccion) < 0.2:
            c.metric("Popularidad real del ejemplo", int(f["popularity"]))
            c.caption(f"Diferencia con la estimación: {abs(prediccion - f['popularity']):.1f} puntos.")
        else:
            c.metric("Con los datos originales del ejemplo", f"{original:.1f}")
            c.caption("Cambiaste el ejemplo, así que su popularidad real ya no corresponde.")
    else:
        c.metric("Error medio del modelo", "± 9,4 puntos")
    st.progress(min(max(prediccion / 100, 0.0), 1.0))
    st.info("Es una estimación, no una garantía. En las pruebas el error medio fue de 9,4 puntos "
            "y el modelo tiende a quedarse corto con las canciones muy populares.")
