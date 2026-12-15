# Clasificador de piedra, papel o tijera

Aplicación web con **Streamlit** y **ONNX Runtime** que clasifica imágenes
en `paper`, `rock` o `scissors`.

**App pública:** _(se completa tras el despliegue en Streamlit Community Cloud)_

## Origen del modelo

- **NB04:** entrenamiento de la CNN (2 bloques Conv2D + MaxPooling, Dense 32, softmax de 3 clases).
- **NB07:** exportación del modelo original a ONNX (`tf2onnx`, opset 13).
- **NB08:** aplicación y despliegue.

El modelo se obtuvo con la **opción B del NB07**: misma arquitectura y parámetros del NB04
(128 × 128, semilla 42, 20 % de validación, 5 épocas, Adam 0,001) entrenada con el dataset
docente `dataset_cnn`. El ONNX es la CNN original exportada: no está cuantificado ni podado.

## Contrato de inferencia

Imagen RGB, tamaño 128 × 128, tensor float32 normalizado dividiendo por 255.
Orden de las salidas: `paper`, `rock`, `scissors`.

## Archivos

- `app.py`: interfaz e inferencia.
- `modelo_cnn.onnx`: CNN exportada desde NB07.
- `class_names.json`: categorías y su orden.
- `model_contract.json`: contrato de entrada.
- `requirements.txt`: bibliotecas de ejecución.

## Verificación del modelo

Medido sobre las **150 imágenes de prueba** del NB04 (50 por clase), que no se usaron para entrenar:

| Métrica | Valor |
|---|---|
| Exactitud en validación (época 5) | 95,6 % |
| Exactitud en prueba (Keras) | 77,3 % |
| Exactitud en prueba (ONNX) | 77,3 % |
| Recall en prueba: paper / rock / scissors | 76 % / 90 % / 66 % |
| Predicciones iguales Keras vs ONNX | 150 de 150 |
| Diferencia máxima de probabilidad Keras vs ONNX | 9 × 10⁻⁷ |

La diferencia entre validación y prueba indica que el modelo generaliza peor a imágenes
nuevas; `scissors` es la clase que más confunde.

## Ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Despliegue

Subir estos archivos a un repositorio GitHub y seleccionar `app.py`
como archivo principal en Streamlit Community Cloud (Python 3.12).

**Nota:** la confianza softmax no garantiza exactitud.
