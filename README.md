# Sistema predictivo agrícola

Dashboard de análisis exploratorio y clasificación de dictámenes para solicitudes de apoyo a semilla certificada de arroz en Nayarit.

## Datos y alcance

- Portal/conjunto: [Adquisición de semilla certificada de cultivos cíclicos (semilla de arroz), ciclo Primavera-Verano 2026](https://www.datos.gob.mx/dataset/adquisicion_material_genetico_insumos_semilla_certificada-arroz_paquete_tecnologico), publicado por SADER.
- Recurso usado: “Listado 1 de productores con dictamen positivo”, correspondiente a Nayarit; la ficha muestra la categoría oficial **Agricultura** y formato CSV.
- Fecha de descarga: **miércoles 9 de diciembre de 2026**. La ficha mostraba última actualización el 26 de noviembre de 2026.
- El archivo de trabajo contiene 320 filas: 305 positivas y 15 negativas. El clasificador estima la clase `dictamen` usando `municipio`, `localidad`, `variedad` y `superficie_ha`.
- `solicitudes_agricolas.csv` es una copia depurada: conserva únicamente esas variables y el objetivo, sin nombres, folios, género, importes ni fechas.
- Se excluyen nombre, folio y `monto_dictaminado`, porque contienen datos personales o información definida después del dictamen que filtraría el objetivo.
- Es una muestra pequeña y muy desbalanceada. La predicción es académica y exploratoria, no una evaluación de elegibilidad ni una recomendación individual. No se debe interpretar la probabilidad como una probabilidad real de recibir apoyo.

## Ejecutar en local

Usa Python 3.10 o posterior. Abre una terminal en esta carpeta y ejecuta:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python entrenar.py
python -m streamlit run app.py
```

`entrenar.py` aparta una prueba final, ajusta el umbral solo con validación cruzada en entrenamiento, imprime accuracy, balanced accuracy y métricas por clase, compara con una referencia mayoritaria y guarda `modelo_agricola.pkl`. En la corrida preparada, la prueba obtuvo 82.5% de accuracy y 55.3% de balanced accuracy; la referencia mayoritaria obtuvo 95.0% y el recall de la clase negativa fue 25%. Por ello, el porcentaje supera 80%, pero el modelo todavía no mejora la referencia global y sus resultados son frágiles. La app presenta también esa limitación, las gráficas, predicción con `predict_proba()` y la recomendación de Groq al solicitarla.

## Configurar Groq

1. Crea una clave en tu cuenta de Groq.
2. Copia `secrets.toml.example` a `.streamlit/secrets.toml`.
3. Sustituye el valor de ejemplo por una clave válida. No subas `secrets.toml` a GitHub.
4. Para Streamlit Community Cloud, agrega `GROQ_API_KEY` en **App settings → Secrets**.

La app consulta los modelos disponibles y selecciona dinámicamente uno de chat, con preferencia por Llama.



