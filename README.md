# 💬 Analizador de Sentimientos en la Nube

**Estudiante:** Marlon Jared Saenz Blanco — No. de cuenta 202230010131
**Asignatura:** Computación en la Nube — Ing. Asalia Zavala — Universidad Tecnológica de Honduras (UTH)

## Descripción del servicio
Servicio web de Procesamiento de Lenguaje Natural (NLP) que analiza reseñas o comentarios de
clientes **en español** y clasifica automáticamente su sentimiento como **Positivo**,
**Negativo** o **Neutral**, mostrando el porcentaje de confianza del modelo.

El modelo es un pipeline de Scikit-Learn (`TfidfVectorizer` + `LogisticRegression`) entrenado
en Google Colab, guardado en GitHub y desplegado en Streamlit Community Cloud.

## Enlaces
| Recurso | Enlace |
|---|---|
| Dataset (Kaggle) | https://www.kaggle.com/datasets/mexwell/amazon-reviews-multi |
| Notebook (Google Colab) | https://colab.research.google.com/drive/1E2flRcx2q3G2QbC4VtqhatY0bI43F-m_ |
| Aplicación (Streamlit) | https://sentimientos-uth-marlon.streamlit.app |

## Datos y modelo
- Se usaron solo las reseñas en español del dataset Amazon Reviews Multi.
- Muestra balanceada de 15,000 reseñas (5,000 por categoría).
- Mapeo de etiquetas: 1–2 ⭐ = Negativo, 3 ⭐ = Neutral, 4–5 ⭐ = Positivo.
- Limpieza: eliminación de nulos y duplicados, conversión a minúsculas, eliminación de HTML,
  enlaces, signos de puntuación y caracteres especiales (se conservan tildes y ñ).
- División: 80% entrenamiento / 20% prueba.
- Exactitud en el conjunto de prueba: **64.17 %** (Negativo F1 0.68 · Neutral F1 0.52 · Positivo F1 0.72)

## Estructura del repositorio
```
analizador-sentimientos/
├── app.py                      # Aplicación web en Streamlit (interfaz y predicción)
├── requirements.txt            # Librerías necesarias
├── modelo_sentimientos.joblib  # Modelo exportado desde Google Colab
├── entrenamiento.ipynb         # Copia del notebook ejecutado en Google Colab
├── capturas/                   # Capturas de pantalla de evidencia
└── README.md                   # Documentación del proyecto
```

## Evidencia de pruebas

### Métricas de evaluación en Google Colab
![Métricas en Google Colab](capturas/metricas_colab.png)

### Clasificador funcionando en Streamlit
![Aplicación en Streamlit](capturas/app_streamlit.png)

### Pruebas en vivo (positiva, negativa y neutral)
| Reseña de prueba | Resultado |
|---|---|
| "Excelente producto, llego rapido y la calidad es muy buena. Lo recomiendo." | 😊 Positivo — 91.3 % |
| "Muy mala compra, se dano en dos dias y no me devolvieron el dinero." | 😠 Negativo — 99.1 % |
| "Esta bien, cumple pero no es nada especial." | 😐 Neutral — 69.7 % |

![Pruebas en vivo](capturas/pruebas_en_vivo.png)

## Ejecución local (opcional)
```bash
pip install -r requirements.txt
streamlit run app.py
```
