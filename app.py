import html
import re

import joblib
import streamlit as st

st.set_page_config(page_title="Analizador de Sentimientos", page_icon="💬")


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_sentimientos.joblib")


def limpiar(texto: str) -> str:
    # Misma limpieza que se usó en el notebook de entrenamiento
    texto = html.unescape(texto)
    texto = re.sub(r"<.*?>", " ", texto)
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)
    texto = texto.lower()
    texto = re.sub(r"[^a-záéíóúüñ0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


ESTILO = {
    "Positivo": ("😊", st.success),
    "Neutral": ("😐", st.info),
    "Negativo": ("😠", st.error),
}

modelo = cargar_modelo()

st.title("💬 Analizador de Sentimientos")
st.write(
    "Escribe o pega la reseña o comentario de un cliente y el modelo la clasificará "
    "como **Positiva**, **Negativa** o **Neutral**."
)

resena = st.text_area(
    "Reseña del cliente",
    height=150,
    placeholder="Ejemplo: El producto llegó a tiempo y la calidad es excelente.",
)

if st.button("Analizar Sentimiento", type="primary"):
    if not resena.strip():
        st.warning("Escribe una reseña antes de analizar.")
    else:
        texto = limpiar(resena)
        prediccion = modelo.predict([texto])[0]
        probabilidades = modelo.predict_proba([texto])[0]
        confianza = probabilidades.max()

        emoji, mostrar = ESTILO.get(prediccion, ("", st.write))
        mostrar(f"{emoji} Sentimiento: **{prediccion}** — confianza del modelo: {confianza:.1%}")

        st.subheader("Probabilidad por categoría")
        for clase, p in sorted(zip(modelo.classes_, probabilidades), key=lambda x: -x[1]):
            st.write(f"{clase}: {p:.1%}")
            st.progress(float(p))

st.caption(
    "Modelo: TF-IDF + Regresión Logística, entrenado con reseñas en español de "
    "Amazon Reviews Multi (Kaggle). Proyecto de Computación en la Nube — UTH."
)
