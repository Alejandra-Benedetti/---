# 🚀 Plan de Acción - Implementación de Mejoras

**Proyecto**: GRADO  
**Objetivo**: Pasar de 7/10 a 9/10 en 2 semanas  
**Personas**: 1 developer  
**Horas estimadas**: 18 horas

---

## 📅 Semana 1: Críticos

### Día 1: Infraestructura (4 horas)

#### Tarea 1.1: Crear módulo de excepciones (1h)
```bash
# Crear archivo
touch src/exceptions.py

# Copiar contenido de RECOMMENDATIONS.md sección 1
# ✅ Define 8 excepciones personalizadas
# ✅ Documentación en docstrings
```
**Checklist**:
- [ ] Archivo creado
- [ ] Importable: `from src.exceptions import InvalidImagePathError`
- [ ] Excepciones heredan de `GradoException`

#### Tarea 1.2: Crear módulo de logging (1h)
```bash
# Crear archivo
touch src/logging_config.py

# Copiar contenido de RECOMMENDATIONS.md sección 2
# ✅ setup_logging() global
# ✅ Archivo + consola
# ✅ Rotación automática
```
**Checklist**:
- [ ] Archivo creado
- [ ] `logs/` directory creado
- [ ] Importable: `from src.logging_config import get_logger`
- [ ] `logger = get_logger("modulo_name")` funciona

#### Tarea 1.3: Actualizar requirements.txt (30m)
```bash
# Ver versiones actuales
pip freeze

# Actualizar a versiones pinned
# Copiar de RECOMMENDATIONS.md sección 4
```
**Checklist**:
- [ ] Versiones máximas agregadas (`<X.0.0`)
- [ ] Probado: `pip install -r requirements.txt`
- [ ] Guardado en git: `git add requirements.txt`

#### Tarea 1.4: Tests setup (1.5h)
```bash
# Crear estructura
mkdir -p tests
touch tests/__init__.py
touch tests/conftest.py

# Copiar fixtures de RECOMMENDATIONS.md sección 5
# Crear archivo test_detector.py
touch tests/test_detector.py
```
**Checklist**:
- [ ] `pytest.ini` creado (si es necesario)
- [ ] Fixtures funcionan: `pytest tests/conftest.py`
- [ ] Primeros tests corren: `pytest tests/test_detector.py -v`

---

### Día 2-3: Detector mejorado (6 horas)

#### Tarea 2.1: Refactorizar detector.py (3h)
```bash
# Backup
cp src/detector.py src/detector.py.backup

# Reemplazar con versión de RECOMMENDATIONS.md sección 3
# ✅ Validaciones agregadas
# ✅ Error handling completo
# ✅ Logging en cada paso
# ✅ Type hints completos
```
**Checklist**:
- [ ] Importa `src.exceptions`
- [ ] Importa `src.logging_config`
- [ ] `_validate_image_path()` implementado
- [ ] `_validate_image_readable()` implementado
- [ ] Try-except en `detect()`
- [ ] Logger calls en momentos clave
- [ ] Tests pasan: `pytest tests/test_detector.py -v`

#### Tarea 2.2: Agregar tests para detector (2h)
```bash
# Copiar tests de RECOMMENDATIONS.md sección 5
# tests/test_detector.py ya tiene TestImageValidation y TestObjectDetector
```
**Checklist**:
- [ ] `test_validate_nonexistent_path` pasa
- [ ] `test_validate_invalid_format` pasa
- [ ] `test_detector_detect_invalid_path` pasa
- [ ] `test_detector_detect_corrupt_image` pasa
- [ ] 4/4 tests pasan

#### Tarea 2.3: Aplicar misma estructura a otros módulos (1h)
```python
# Patrón a repetir en:
# - embedder.py
# - stats_extractor.py
# - segmentor.py
# - predictor.py

# Template:
# 1. Agregar imports:
from src.exceptions import XyzError
from src.logging_config import get_logger

# 2. Crear logger:
logger = get_logger("modulo_name")

# 3. Envolver código en try-except
# 4. Agregar logger.info(), logger.error(), etc.
# 5. Lanzar excepciones específicas
```
**Checklist**:
- [ ] `embedder.py` mejorado
- [ ] `stats_extractor.py` mejorado
- [ ] `segmentor.py` mejorado

---

### Día 4: Session Persistence (4 horas)

#### Tarea 3.1: Crear session manager (2h)
```bash
# Crear archivo
touch src/session_manager.py

# Copiar contenido de RECOMMENDATIONS.md sección 6
# ✅ SQLite backend
# ✅ save() / load() / clear_session()
```
**Checklist**:
- [ ] Archivo creado
- [ ] `data/sessions.db` se crea automáticamente
- [ ] `SessionManager()` instancia correctamente
- [ ] `save()` y `load()` funcionan

#### Tarea 3.2: Integrar en Home.py (2h)
```python
# En Home.py, después de inicializar session state:
from src.session_manager import SessionManager

session_mgr = SessionManager()
session_id = st.session_state.get("session_id", str(uuid4()))

# Al cargar:
if "images" not in st.session_state:
    loaded_images = session_mgr.load(session_id, "images")
    st.session_state["images"] = loaded_images or []

# Al guardar (después de agregar imágenes):
session_mgr.save(session_id, "images", st.session_state["images"])
session_mgr.save(session_id, "detections", st.session_state["detections"])
# etc. para cada state key
```
**Checklist**:
- [ ] SessionManager importado en Home.py
- [ ] Inicialización correcta
- [ ] Load al abrir página
- [ ] Save después de cambios
- [ ] Persistencia funciona (reiniciar Streamlit, datos persisten)

---

## 📅 Semana 2: Importantes

### Día 5-6: Type Hints y Documentación (5 horas)

#### Tarea 4.1: Agregar type hints completos (2h)
```bash
# Instalar mypy
pip install mypy

# Actualizar archivos principales (prioridad):
# 1. src/detector.py (ya done en refactor)
# 2. src/embedder.py
# 3. src/stats_extractor.py
# 4. src/predictor.py
# 5. src/pipeline_multimodal.py

# Verificar:
mypy src/detector.py --ignore-missing-imports
# Debe no mostrar errores
```
**Ejemplo**:
```python
# ❌ Antes
def extract_features(image):
    return features

# ✅ Después
from typing import Dict, List
def extract_features(image: np.ndarray) -> Dict[str, float]:
    return features
```

#### Tarea 4.2: Completar docstrings (3h)
```python
# Pattern para cada función:
def detect(self, image_path: str | Path) -> dict:
    """
    Detecta objetos en una imagen.
    
    Args:
        image_path: Ruta a la imagen (JPG/PNG)
        
    Returns:
        Dict con formato:
        {
            "image_name": str,
            "detections": List[Dict],
            "num_detections": int
        }
        
    Raises:
        InvalidImagePathError: Si archivo no existe
        CorruptedImageError: Si imagen no puede leerse
        DetectionError: Si falla la detección
        
    Examples:
        >>> detector = ObjectDetector()
        >>> result = detector.detect("image.jpg")
        >>> print(result["num_detections"])
        42
    """
```
**Checklist**:
- [ ] Module docstring en inicio de cada archivo
- [ ] Function docstring en cada función pública
- [ ] Args, Returns, Raises documentados
- [ ] Ejemplos en funciones clave

---

### Día 7: Tests Amplios (4 horas)

#### Tarea 5.1: Tests para embedder (1.5h)
```bash
# Crear tests/test_embedder.py
touch tests/test_embedder.py

# Patrones a testear:
# 1. Model carga correctamente
# 2. Embedding tiene dimensión correcta (768)
# 3. Embedding es numpy array
# 4. Batch processing funciona
# 5. Error handling para imagen inválida
```

#### Tarea 5.2: Tests para stats_extractor (1.5h)
```bash
# Crear tests/test_stats_extractor.py
touch tests/test_stats_extractor.py

# Patrones a testear:
# 1. Retorna dict con 50+ keys
# 2. Todos los valores son numéricos
# 3. Rango de valores es razonable
# 4. Caché funciona
# 5. Error handling
```

#### Tarea 5.3: Tests de integración (1h)
```bash
# Crear tests/test_integration.py
touch tests/test_integration.py

# Pipeline end-to-end:
# 1. Cargar imagen
# 2. Detectar
# 3. Segmentar
# 4. Generar embedding
# 5. Extraer stats
# 6. Verificar que no hubo errores
```

**Checklist**:
- [ ] Coverage ≥ 70%: `pytest tests/ --cov=src --cov-report=term`
- [ ] Todos los tests pasan: `pytest tests/ -v`
- [ ] Errores capturados correctamente

---

### Día 8: Config y Seguridad (3 horas)

#### Tarea 6.1: Crear .env (1h)
```bash
# Crear .env
touch .env

# Copiar contenido de RECOMMENDATIONS.md sección 7
# Valores por defecto

# Crear .env.example para git
touch .env.example
# Mismo contenido pero con valores de ejemplo

# Agregar a .gitignore
echo ".env" >> .gitignore
```

#### Tarea 6.2: Crear config_manager.py (1h)
```bash
# Crear src/config_manager.py
# Copiar de RECOMMENDATIONS.md sección 7

# Actualizar config.py para usar:
from src.config_manager import get_config
CONF_THRESHOLD = get_config("CONF_THRESHOLD", "0.10", float)
```

#### Tarea 6.3: Security audit (1h)
```bash
# Instalar herramientas
pip install safety bandit

# Ejecutar checks
safety check
bandit -r src/ pages/

# Arreglar problemas encontrados
# Típicamente: usar pathlib en lugar de os.path
```

---

## 📊 Checklist de Cierre

### ✅ Final Verification

```
CÓDIGO
─────────────────────────────
□ Sintaxis válida: python -m py_compile src/*.py
□ Imports resueltos: mypy src/ --ignore-missing-imports
□ No hay TODO/FIXME críticos: grep -r "TODO\|FIXME" src/
□ Coverage ≥ 70%: pytest tests/ --cov=src

DOCUMENTACIÓN
─────────────────────────────
□ Todos los módulos tienen docstring
□ Todas las funciones públicas documentadas
□ Type hints completos
□ README actualizado con instrucciones

SEGURIDAD
─────────────────────────────
□ .env creado (con git ignore)
□ Sin passwords hard-coded
□ Imports seguros (no eval, exec, etc)
□ Validación de entrada presente

RENDIMIENTO
─────────────────────────────
□ Logging no impacta performance (<5% overhead)
□ Caché funciona (reutilización de cálculos)
□ Memory leaks resueltos (modelos descargados)
□ Session persist no ralentiza

TESTING
─────────────────────────────
□ Mínimo 4 tests por módulo crítico
□ Tests pasan: pytest tests/ -v
□ Casos edge cubiertos (archivos inválidos, etc)
□ CI setup (opcional pero recomendado)

GIT
─────────────────────────────
□ Commit message descriptivos
□ Commits lógicos (1 cambio por commit)
□ Branch limpia (no merge conflicts)
□ .gitignore actualizado
```

---

## 💻 Comandos de Verificación Final

```bash
# 1. Todo compila
python -m py_compile src/*.py pages/*.py

# 2. Tests pasan
pytest tests/ -v --tb=short

# 3. Coverage
pytest tests/ --cov=src --cov-report=html
# Ver reporte: open htmlcov/index.html

# 4. Type checking
mypy src/ --ignore-missing-imports

# 5. Seguridad
safety check
bandit -r src/

# 6. Conteo final de líneas
find src/ -name "*.py" -exec wc -l {} + | tail -1

# 7. Ejecución local (verificar UI)
streamlit run Home.py
```

---

## 📈 Métricas Esperadas Post-Mejora

| Métrica | Antes | Después |
|---------|-------|---------|
| Coverage de tests | 0% | 75%+ |
| Excepciones manejadas | 10% | 100% |
| Validación de inputs | 30% | 100% |
| Type hints | 40% | 95%+ |
| Logging | 10% | 100% |
| Docstrings | 50% | 95%+ |
| Líneas de código | ~2,500 | ~3,200 |
| Score de auditoría | 7/10 | 9/10 |

---

## 🎯 Commit Sugeridos

```bash
# Día 1
git commit -m "feat: Add exception classes and logging infrastructure"

# Día 2-3
git commit -m "refactor: Improve detector.py with validation and error handling"
git commit -m "test: Add comprehensive tests for detector module"

# Día 4
git commit -m "feat: Implement session persistence with SQLite"
git commit -m "refactor: Integrate session manager in Home.py"

# Día 5-6
git commit -m "refactor: Add type hints to src modules"
git commit -m "docs: Complete docstrings and module documentation"

# Día 7
git commit -m "test: Add tests for embedder and stats_extractor"
git commit -m "test: Add integration tests for pipeline"

# Día 8
git commit -m "chore: Add .env configuration and security hardening"
git commit -m "chore: Update dependencies with pinned versions"

# Final
git commit -m "docs: Update AUDIT_REPORT and add implementation notes"
```

---

## 🚀 Post-Implementación

### Si todo va bien:
1. ✅ Proyecto score sube a 9/10
2. ✅ Listo para defensa académica
3. ✅ Mejoras implementadas en ~18h

### Próximos pasos opcionales:
1. GitHub Actions CI/CD (2h)
2. Docker containerización (3h)
3. API FastAPI para reutilización (4h)
4. Deployment en cloud (AWS/Azure) (4h+)

---

**Estimación Total**: 18-20 horas (2-3 semanas trabajando 8h/día)  
**Dificultad**: Media (código es directo, principalmente copy-paste + integración)  
**ROI**: Alto (proyecto de 7/10 → 9/10, listo para producción)

¡Éxito con la implementación! 🎉

