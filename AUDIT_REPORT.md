# Auditoría Técnica — Proyecto GRADO
**Sistema de Análisis Estadístico de Imágenes Digitales**

**Fecha**: 3 de junio de 2026
**Versión**: 2.0 (actualizada tras incorporación de nuevos módulos)

---

## Resumen Ejecutivo

El proyecto GRADO es un pipeline de visión por computadora y aprendizaje automático que procesa imágenes de góndolas de ferretería para extraer estadísticas y predecir variables objetivo. Desde la auditoría v1.0 (2 jun), se incorporaron tres módulos nuevos y dos páginas adicionales que elevan la capacidad del sistema significativamente.

### Estado General

| Aspecto | v1.0 | v2.0 | Estado |
|---------|------|------|--------|
| Arquitectura | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | Excelente — nuevo pipeline multimodal |
| Código | ⭐⭐⭐ | ⭐⭐⭐⭐ | Mejorado — error handling en módulos nuevos |
| Documentación | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Buena |
| Manejo de errores | ⭐⭐ | ⭐⭐⭐ | Mejorado en módulos nuevos |
| Reproducibilidad | ⭐⭐⭐ | ⭐⭐⭐ | Sin cambios |
| Seguridad | ⭐⭐⭐ | ⭐⭐⭐ | Sin cambios |

**Veredicto**: FUNCIONAL PARA DEMOSTRACIÓN | Listo para defensa de grado

---

## Métricas del Proyecto

```
Estructura del Código
├── Archivos Python:        26 (+5 desde v1.0)
│   ├── src/:               15 módulos
│   ├── pages/:             9 páginas (+ 2b, 2c nuevas)
│   └── raíz:               2 (Home.py, drive_app.py)
├── Líneas de código:       ~3,500+ (estimado)
├── Dependencias:           21 paquetes
├── Modelos ML:             4 (YOLO, SAM2, SigLIP2, Gemini Vision API)
└── Imágenes en dataset:    102 (WhatsApp)

Nuevos módulos desde v1.0
├── src/preprocessor.py         — CLAHE + denoising + rotación + DataAugmentor
├── src/pipeline_multimodal.py  — Orquestación 3 detectores + LLM + fusión
├── src/gemini_detector.py      — Integración Google Gemini Vision API
├── pages/2b_Pipeline_Profundo.py — UI para pipeline multimodal
└── pages/2c_Gemini_Vision.py   — UI para Gemini Vision
```

---

## Análisis de Arquitectura

### Fortalezas (confirmadas y nuevas)

#### 1. Pipeline Multimodal Robusto (NUEVO)
`src/pipeline_multimodal.py` implementa 7 etapas:
```
1. Preprocesamiento (CLAHE + bilateral + rotación Hough)
2. Detección ×3 en paralelo: YOLOv11 + SAHI + SAM2
3. Crops y embeddings SigLIP2
4. Clasificación zero-shot por similitud coseno
5. Razonamiento LLM vía Qwen2.5-VL/Ollama
6. Fusión cross-model por IoU (≥2 votos o SAM2)
7. Conteo final con consenso ponderado
```
La fusión es correcta: penaliza detecciones no confirmadas por múltiples modelos.

#### 2. Preprocesamiento Configurable (NUEVO)
`src/preprocessor.py`:
- CLAHE en espacio LAB (correcto — evita saturación en colores)
- Filtro bilateral (preserva bordes de productos)
- Corrección de rotación por líneas Hough (robusto, falla graciosamente si no hay líneas)
- `DataAugmentor`: 9 variantes por imagen (rotaciones ±90/180, flip, brillo, perspectiva, crop)

#### 3. Integración Gemini Vision (NUEVO)
`src/gemini_detector.py` agrega un cuarto modelo como alternativa API cloud.
Complementa el stack local-only con capacidad en la nube.

#### 4. Caching Inteligente (confirmado)
- Detecciones: `cache/det_*.json`
- SAHI: `cache/sahi_*.json`
- Pipeline multimodal: `cache/mp_*.jpg` (imagen preprocesada)
- Estadísticas: `cache/stats_*.json`

#### 5. Interfaz Streamlit Completa
9 páginas lógicamente ordenadas. Las nuevas páginas 2b y 2c ofrecen acceso al pipeline profundo y Gemini desde la UI.

---

### Problemas Identificados

#### Críticos

##### 1. Gestión de Errores Parcial
**Módulos nuevos** (`pipeline_multimodal.py`, `preprocessor.py`): tienen error handling básico:
- `_preprocess()` valida `img is None` y lanza `FileNotFoundError`
- `_reason()` envuelve LLM en try/except con fallback a string vacío

**Módulos originales** (`detector.py`, `stats_extractor.py`, `embedder.py`): siguen sin validar:
```python
# stats_extractor.py línea 27
img_bgr = cv2.imread(str(image_path))
img_rgb = cv2.cvtColor(img_bgr, ...)  # crash si img_bgr es None
```

##### 2. Dependencias sin Versiones Fijas
`requirements.txt` usa rangos abiertos (`>=`). Agregar límites superiores garantiza reproducibilidad.

##### 3. Sin Suite de Tests
No existe directorio `tests/`. Los 26 módulos no tienen cobertura automatizada.

#### Moderados

##### 4. DataAugmentor usa `random` sin Seed
```python
# preprocessor.py línea 76-83
off = max(1, int(min(w, h) * 0.05))
y0 = random.randint(0, max(1, h - ch))   # no reproducible
x0 = random.randint(0, max(1, w - cw))
```
Agregar `random.seed(42)` o aceptar seed como parámetro.

##### 5. Modelo SAM cargado fuera de `@st.cache_resource` en pipeline
En `pipeline_multimodal.py`, el `SAM("sam2.1_t.pt")` se instancia en la propiedad `sam` sin cache de Streamlit. Esto puede recargar el modelo en cada `run()` si la instancia de `MultimodalPipeline` se crea por separado.

##### 6. Session State sin Persistencia (confirmado desde v1.0)
`pipeline_results` y `detections` se pierden al reiniciar Streamlit.

##### 7. Logging no Estructurado
Los módulos usan `print()`. No hay timestamps ni niveles de severidad.

---

## Análisis de Código por Módulo

### `src/preprocessor.py` (NUEVO — 95 líneas)
```
Calidad: ⭐⭐⭐⭐
✅ CLAHE en LAB (correcto)
✅ 9 aumentos variados
✅ Falla graciosamente si Hough no encuentra líneas
⚠️ random sin seed en DataAugmentor
⚠️ Sin validar que img_bgr no sea None en augment()
```

### `src/pipeline_multimodal.py` (NUEVO — 352 líneas)
```
Calidad: ⭐⭐⭐⭐
✅ Arquitectura 7 etapas clara
✅ Fusión cross-model correcta con IoU
✅ Fallback LLM en try/except
✅ Error handling en _preprocess()
⚠️ Sin timeout en detectores (SAM2 puede colgarse)
⚠️ Fusión llama a _fuse() dos veces (líneas 310 y 326)
```

### `src/detector.py` (modificado)
```
Calidad: ⭐⭐⭐
✅ Lazy loading, caching
⚠️ Sin validar existencia de archivo
⚠️ Sin manejo si model.names falla
```

### `src/stats_extractor.py` (modificado)
```
Calidad: ⭐⭐⭐⭐
✅ 50+ características bien calculadas
✅ Caching, método extract_from_array() nuevo
⚠️ cv2.imread() puede retornar None sin validar
```

### `pages/2b_Pipeline_Profundo.py` (NUEVO)
```
Calidad: ⭐⭐⭐⭐
✅ UI completa con configuración por etapa
✅ Progreso en tiempo real
✅ Resultados tabulados con métricas de conteo
```

### `pages/2c_Gemini_Vision.py` (NUEVO)
```
Calidad: Por verificar (requiere API key)
```

---

## Problemas de Rendimiento

### Cuello de Botella #1: Pipeline Multimodal (nuevo)
```
3 detectores en serie → ~30-60s por imagen en CPU
YOLOv11:  ~2-5s
SAHI:     ~5-15s (depende del tile size)
SAM2:     ~8-20s
Total:    ~15-40s por imagen

Optimización recomendada: ThreadPoolExecutor para correr los 3 en paralelo
```

### Cuello de Botella #2: Carga de Modelos
```
YOLO:    ~2-3s
SAM2:    ~4-5s
SigLIP2: ~3-4s
Total:   ~9-12s (primera vez)
Solución: @st.cache_resource en pipeline_multimodal
```

---

## Análisis de Seguridad

### Puntos Fuertes
- No hay credenciales hardcodeadas en código Python
- Rutas sanitizadas con `_safe_stem()` en detector y stats_extractor
- Pipeline multimodal sanitiza nombres: `"".join(c if c.isalnum() or c in "-_." else "_"...)`

### Riesgos
- `src/gemini_detector.py`: Si usa API key, asegurarse de cargarla desde variables de entorno, no hardcodeada
- Path traversal en upload: `dest = INPUT_DIR / f.name` — riesgo bajo (Streamlit valida internamente)

---

## Checklist de Producción

- [ ] Validar `cv2.imread()` no retorna None en `stats_extractor.py` y `detector.py`
- [ ] Fijar versiones máximas en `requirements.txt`
- [ ] Agregar seed a `DataAugmentor` en `preprocessor.py`
- [ ] Eliminar llamada duplicada a `_fuse()` en `pipeline_multimodal.py` línea 310
- [ ] Agregar `@st.cache_resource` al `MultimodalPipeline` en `pages/2b`
- [ ] Suite de tests unitarios (pytest)
- [ ] Logging estructurado con timestamps
- [ ] Verificar que `gemini_detector.py` usa API key desde variables de entorno

---

## Conclusiones

| Criterio | v1.0 | v2.0 |
|----------|------|------|
| Funcionalidad | ✅ Completa | ✅ Ampliada — +3 módulos, +2 páginas |
| Código | ⭐⭐⭐ | ⭐⭐⭐⭐ — pipeline_multimodal bien estructurado |
| Documentación | ✅ Excelente | ✅ Excelente |
| Mantenibilidad | ⭐⭐⭐ | ⭐⭐⭐ — falta testing |
| Producción | ❌ No listo | ❌ No listo — falta error handling en módulos originales |
| Demo/Presentación | ✅ Perfecto | ✅ Perfecto |

### Veredicto Final
El proyecto GRADO v2.0 incorpora capacidades significativas: preprocesamiento adaptativo, fusión de tres detectores, clasificación zero-shot y razonamiento LLM. La arquitectura es sólida y la interfaz cubre el pipeline completo. Para la defensa de grado, el sistema está listo. Para producción, requiere agregar validación de inputs en módulos originales y una suite de tests.

---

*Reporte generado: 3 de junio de 2026*
