# 💡 Recomendaciones de Refactorización - Proyecto GRADO

## Introducción
Este documento contiene ejemplos de refactorización para los problemas críticos identificados en la auditoría. Se incluye código antes/después.

---

## 1️⃣ Crear Módulo de Excepciones Personalizadas

### Archivo: `src/exceptions.py`

```python
"""
Excepciones personalizadas para el proyecto GRADO.
Centraliza el manejo de errores del pipeline.
"""

class GradoException(Exception):
    """Excepción base para todo el proyecto."""
    pass


class ImageValidationError(GradoException):
    """Error al validar imagen (formato, tamaño, corrupción)."""
    pass


class InvalidImagePathError(ImageValidationError):
    """La ruta de imagen no existe o no es accesible."""
    pass


class InvalidImageFormatError(ImageValidationError):
    """El formato de imagen no es soportado."""
    pass


class CorruptedImageError(ImageValidationError):
    """La imagen no puede ser leída (está corrompida)."""
    pass


class ModelLoadError(GradoException):
    """Error al cargar un modelo (YOLO, SAM, embedder, etc)."""
    pass


class ModelNotAvailableError(ModelLoadError):
    """El modelo especificado no está disponible localmente."""
    pass


class DetectionError(GradoException):
    """Error durante la detección de objetos."""
    pass


class SegmentationError(GradoException):
    """Error durante la segmentación."""
    pass


class EmbeddingError(GradoException):
    """Error durante la generación de embeddings."""
    pass


class PredictionError(GradoException):
    """Error durante la predicción con XGBoost."""
    pass


class CacheError(GradoException):
    """Error al leer/escribir caché."""
    pass


class ConfigurationError(GradoException):
    """Error en la configuración del proyecto."""
    pass
```

---

## 2️⃣ Crear Módulo de Logging Centralizado

### Archivo: `src/logging_config.py`

```python
"""
Configuración centralizada de logging para el proyecto GRADO.
Proporciona logger consistente en todo el pipeline.
"""

import logging
import logging.handlers
from pathlib import Path
from config import BASE_DIR

# Crear directorio de logs
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Archivo de log
LOG_FILE = LOG_DIR / "grado.log"
LOG_LEVEL = logging.INFO

# Formato con timestamp
FORMATTER = logging.Formatter(
    fmt='%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


def setup_logging(level=LOG_LEVEL):
    """
    Configura el logging para toda la aplicación.
    
    Args:
        level: Nivel de logging (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    logger = logging.getLogger("grado")
    logger.setLevel(level)
    
    # Evitar duplicar handlers
    if logger.hasHandlers():
        return logger
    
    # Handler para archivo
    file_handler = logging.handlers.RotatingFileHandler(
        LOG_FILE,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(FORMATTER)
    logger.addHandler(file_handler)
    
    # Handler para consola
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(FORMATTER)
    logger.addHandler(console_handler)
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """Obtiene un logger configurado para un módulo."""
    return logging.getLogger(f"grado.{name}")


# Inicializar logging al importar
setup_logging()
```

---

## 3️⃣ Refactorizar `detector.py` con Error Handling

### Archivo: `src/detector.py` (Mejorado)

```python
"""
Detector de objetos basado en YOLOv11.
Incluye validación, error handling y logging.
"""

import re
import cv2
import json
import logging
from pathlib import Path
from typing import Optional

from config import YOLO_MODEL, CONF_THRESHOLD, IOU_THRESHOLD, CACHE_DIR
from src.exceptions import (
    InvalidImagePathError,
    InvalidImageFormatError,
    CorruptedImageError,
    ModelLoadError,
    DetectionError,
    CacheError
)
from src.logging_config import get_logger

logger = get_logger("detector")

VALID_IMAGE_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}


def _safe_stem(s: str) -> str:
    """Sanitiza un nombre de archivo."""
    return re.sub(r"[^A-Za-z0-9\-_.]", "_", s)


def _validate_image_path(image_path: Path) -> None:
    """
    Valida que la ruta de imagen sea válida.
    
    Args:
        image_path: Ruta a la imagen
        
    Raises:
        InvalidImagePathError: Si la ruta no existe
        InvalidImageFormatError: Si el formato no es soportado
    """
    if not image_path.exists():
        logger.error(f"Imagen no existe: {image_path}")
        raise InvalidImagePathError(f"Archivo no encontrado: {image_path}")
    
    if image_path.suffix.lower() not in VALID_IMAGE_FORMATS:
        logger.error(f"Formato no soportado: {image_path.suffix}")
        raise InvalidImageFormatError(
            f"Formato {image_path.suffix} no soportado. "
            f"Use: {', '.join(VALID_IMAGE_FORMATS)}"
        )


def _validate_image_readable(image_path: Path) -> None:
    """
    Valida que la imagen pueda ser leída correctamente.
    
    Args:
        image_path: Ruta a la imagen
        
    Raises:
        CorruptedImageError: Si la imagen no puede ser leída
    """
    img = cv2.imread(str(image_path))
    if img is None:
        logger.error(f"Imagen corrompida o no legible: {image_path}")
        raise CorruptedImageError(f"No se pudo leer la imagen: {image_path}")


class ObjectDetector:
    """Detector de objetos con YOLOv11."""
    
    def __init__(
        self,
        model_path: str = YOLO_MODEL,
        conf: float = CONF_THRESHOLD,
        iou: float = IOU_THRESHOLD
    ):
        """
        Inicializa el detector.
        
        Args:
            model_path: Ruta al modelo YOLO
            conf: Umbral de confianza (0-1)
            iou: Umbral de IoU para NMS (0-1)
            
        Raises:
            ConfigurationError: Si los parámetros son inválidos
        """
        if not 0 <= conf <= 1:
            raise ValueError(f"conf debe estar entre 0 y 1, got {conf}")
        if not 0 <= iou <= 1:
            raise ValueError(f"iou debe estar entre 0 y 1, got {iou}")
        
        self._model = None
        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        
        logger.info(f"ObjectDetector inicializado - modelo: {model_path}, "
                   f"conf: {conf}, iou: {iou}")
    
    @property
    def model(self):
        """Carga el modelo de forma lazy."""
        if self._model is None:
            try:
                logger.info(f"Cargando modelo YOLO: {self.model_path}")
                from ultralytics import YOLO
                self._model = YOLO(self.model_path)
                logger.info("Modelo YOLO cargado exitosamente")
            except ImportError as e:
                logger.error("ultralytics no está instalado")
                raise ModelLoadError(
                    "Instale ultralytics: pip install ultralytics"
                ) from e
            except Exception as e:
                logger.error(f"Error cargando modelo YOLO: {e}")
                raise ModelLoadError(f"Fallo al cargar YOLO: {e}") from e
        
        return self._model
    
    def detect(self, image_path: str | Path) -> dict:
        """
        Detecta objetos en una imagen.
        
        Args:
            image_path: Ruta a la imagen
            
        Returns:
            Dict con detecciones
            
        Raises:
            InvalidImagePathError: Si la ruta es inválida
            CorruptedImageError: Si la imagen está corrompida
            DetectionError: Si falla la detección
            CacheError: Si falla la caché
        """
        image_path = Path(image_path)
        
        # Validar imagen
        try:
            _validate_image_path(image_path)
            _validate_image_readable(image_path)
        except Exception as e:
            logger.error(f"Validación de imagen falló: {e}")
            raise
        
        # Intentar caché
        cache_file = CACHE_DIR / f"det_{_safe_stem(image_path.stem)}.json"
        if cache_file.exists():
            try:
                result = json.loads(cache_file.read_text(encoding="utf-8"))
                logger.debug(f"Detección desde caché: {image_path.name}")
                return result
            except Exception as e:
                logger.warning(f"Caché corrupta, re-procesando: {e}")
                cache_file.unlink(missing_ok=True)
        
        # Ejecutar detección
        try:
            logger.info(f"Detectando objetos en: {image_path.name}")
            results = self.model(
                str(image_path),
                conf=self.conf,
                iou=self.iou,
                verbose=False,
            )
            
            detections = []
            for r in results:
                if r.boxes is None or len(r.boxes) == 0:
                    logger.debug(f"No objects detected in {image_path.name}")
                    continue
                
                for box in r.boxes:
                    try:
                        detections.append({
                            "class_id": int(box.cls[0]),
                            "class_name": self.model.names[int(box.cls[0])],
                            "confidence": float(box.conf[0]),
                            "bbox": box.xyxy[0].tolist(),
                            "bbox_norm": box.xywhn[0].tolist(),
                        })
                    except Exception as e:
                        logger.warning(f"Error procesando box: {e}")
                        continue
            
            result = {
                "image_name": image_path.name,
                "detections": detections,
                "num_detections": len(detections)
            }
            
            # Guardar en caché
            try:
                cache_file.write_text(json.dumps(result), encoding="utf-8")
                logger.debug(f"Detecciones en caché: {cache_file}")
            except Exception as e:
                logger.warning(f"Error escribiendo caché: {e}")
                # Continuar aunque falle caché
            
            logger.info(f"Detección completa: {len(detections)} objetos en {image_path.name}")
            return result
            
        except Exception as e:
            logger.error(f"Error en detección: {e}", exc_info=True)
            raise DetectionError(f"Fallo en YOLOv11 detection: {e}") from e
```

---

## 4️⃣ Actualizar `requirements.txt` con Versiones Pinned

### requirements.txt (Mejorado)

```
# Web Framework
streamlit>=1.35.0,<2.0.0

# Computer Vision
ultralytics>=8.2.0,<9.0.0
supervision>=0.21.0,<1.0.0
opencv-python>=4.9.0,<5.0.0
Pillow>=10.0.0,<11.0.0
scikit-image>=0.22.0,<1.0.0

# Deep Learning
torch>=2.1.0,<2.3.0
torchvision>=0.16.0,<0.18.0
transformers>=4.40.0,<5.0.0

# Machine Learning & Stats
xgboost>=2.0.0,<3.0.0
scikit-learn>=1.4.0,<2.0.0
shap>=0.45.0,<1.0.0
scipy>=1.12.0,<2.0.0

# Embeddings
faiss-cpu>=1.8.0,<2.0.0

# Data Processing
numpy>=1.24.0,<2.0.0
pandas>=2.0.0,<3.0.0

# Visualization
plotly>=5.20.0,<6.0.0
matplotlib>=3.8.0,<4.0.0

# Export
fpdf2>=2.7.0,<3.0.0
openpyxl>=3.1.0,<4.0.0

# HTTP
requests>=2.31.0,<3.0.0

# Development (opcional, comentar en producción)
# pytest>=7.0.0,<8.0.0
# mypy>=1.0.0,<2.0.0
# black>=23.0.0,<24.0.0
# flake8>=6.0.0,<7.0.0
# safety>=2.3.0,<3.0.0
```

---

## 5️⃣ Agregar Suite de Tests Básicos

### Archivo: `tests/conftest.py`

```python
"""
Configuración de pytest compartida entre tests.
Define fixtures reutilizables.
"""

import pytest
from pathlib import Path
import tempfile
import shutil
from PIL import Image
import numpy as np

# Directorio de tests
TEST_DIR = Path(__file__).parent
PROJECT_DIR = TEST_DIR.parent


@pytest.fixture
def temp_dir():
    """Crea un directorio temporal para tests."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_image_path(temp_dir):
    """Crea una imagen de prueba válida."""
    # Generar imagen RGB aleatoria
    img_array = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    
    path = temp_dir / "test_image.jpg"
    img.save(path)
    return path


@pytest.fixture
def corrupt_image_path(temp_dir):
    """Crea un archivo "imagen" corrupta."""
    path = temp_dir / "corrupt.jpg"
    path.write_text("This is not an image")
    return path
```

### Archivo: `tests/test_detector.py`

```python
"""Tests para el módulo detector."""

import pytest
from pathlib import Path
from src.detector import ObjectDetector, _validate_image_path
from src.exceptions import (
    InvalidImagePathError,
    InvalidImageFormatError,
    CorruptedImageError
)


class TestImageValidation:
    """Tests para validación de imágenes."""
    
    def test_validate_nonexistent_path(self, temp_dir):
        """Debe fallar si la imagen no existe."""
        nonexistent = temp_dir / "nonexistent.jpg"
        
        with pytest.raises(InvalidImagePathError):
            _validate_image_path(nonexistent)
    
    def test_validate_invalid_format(self, temp_dir):
        """Debe fallar si el formato no es soportado."""
        invalid_file = temp_dir / "file.txt"
        invalid_file.write_text("test")
        
        with pytest.raises(InvalidImageFormatError):
            _validate_image_path(invalid_file)
    
    def test_validate_valid_image(self, sample_image_path):
        """Debe pasar si la imagen es válida."""
        # No debe lanzar excepción
        _validate_image_path(sample_image_path)


class TestObjectDetector:
    """Tests para ObjectDetector."""
    
    def test_detector_init_invalid_conf(self):
        """Debe fallar si conf está fuera de rango."""
        with pytest.raises(ValueError):
            ObjectDetector(conf=1.5)
    
    def test_detector_init_invalid_iou(self):
        """Debe fallar si iou está fuera de rango."""
        with pytest.raises(ValueError):
            ObjectDetector(iou=-0.1)
    
    def test_detector_detect_invalid_path(self):
        """Debe lanzar InvalidImagePathError."""
        detector = ObjectDetector()
        
        with pytest.raises(InvalidImagePathError):
            detector.detect("nonexistent.jpg")
    
    def test_detector_detect_corrupt_image(self, corrupt_image_path):
        """Debe lanzar CorruptedImageError."""
        detector = ObjectDetector()
        
        with pytest.raises(CorruptedImageError):
            detector.detect(corrupt_image_path)
    
    def test_detector_detect_valid_image(self, sample_image_path):
        """Debe detectar objetos en imagen válida."""
        detector = ObjectDetector(conf=0.5)
        result = detector.detect(sample_image_path)
        
        assert isinstance(result, dict)
        assert "detections" in result
        assert "num_detections" in result
        assert result["image_name"] == sample_image_path.name
```

---

## 6️⃣ Persistencia de Session State

### Archivo: `src/session_manager.py`

```python
"""
Gestor de persistencia para session state de Streamlit.
Guarda y recupera el estado en SQLite.
"""

import sqlite3
import json
import logging
from pathlib import Path
from typing import Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class SessionManager:
    """Gestor de session state con persistencia en SQLite."""
    
    def __init__(self, db_path: Path = None):
        """
        Inicializa el gestor.
        
        Args:
            db_path: Ruta a la base de datos SQLite
        """
        if db_path is None:
            from config import BASE_DIR
            db_path = BASE_DIR / "data" / "sessions.db"
        
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    def _init_db(self):
        """Inicializa la base de datos si no existe."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_session_key 
                    ON sessions(session_id, key)
                """)
                conn.commit()
                logger.info("Base de datos de sessions inicializada")
        except Exception as e:
            logger.error(f"Error inicializando DB: {e}")
            raise
    
    def save(self, session_id: str, key: str, value: Any):
        """Guarda un valor en la sesión."""
        try:
            serialized = json.dumps(value, default=str)
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO sessions (session_id, key, value, updated_at)
                    VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                """, (session_id, key, serialized))
                conn.commit()
            logger.debug(f"Guardado: {session_id}.{key}")
        except Exception as e:
            logger.error(f"Error guardando: {e}")
    
    def load(self, session_id: str, key: str) -> Optional[Any]:
        """Carga un valor de la sesión."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    "SELECT value FROM sessions WHERE session_id = ? AND key = ?",
                    (session_id, key)
                )
                row = cursor.fetchone()
                if row:
                    return json.loads(row[0])
                return None
        except Exception as e:
            logger.error(f"Error cargando: {e}")
            return None
    
    def clear_session(self, session_id: str):
        """Limpia una sesión completa."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                conn.commit()
            logger.info(f"Sesión limpiada: {session_id}")
        except Exception as e:
            logger.error(f"Error limpiando sesión: {e}")


# Ejemplo de uso en Home.py
if __name__ == "__main__":
    import streamlit as st
    
    # Inicializar manager
    session_mgr = SessionManager()
    
    # Guardar
    session_id = st.session_state.get("session_id", "demo")
    session_mgr.save(session_id, "images", ["img1.jpg", "img2.jpg"])
    
    # Cargar
    images = session_mgr.load(session_id, "images")
    print(f"Imágenes guardadas: {images}")
```

---

## 7️⃣ Mejorar Configuración con .env

### Archivo: `.env.example`

```env
# Configuración de modelos
YOLO_MODEL=yolo11s.pt
SAM_MODEL=sam2.1_t.pt
SIGLIP_MODEL=google/siglip-base-patch16-224
QWEN_MODEL=qwen2.5-vl:7b

# URLs
OLLAMA_URL=http://localhost:11434

# Umbrales de detección
CONF_THRESHOLD=0.10
IOU_THRESHOLD=0.40

# Logging
LOG_LEVEL=INFO

# Base de datos
DATABASE_URL=sqlite:///data/sessions.db

# Streamlit
STREAMLIT_SERVER_PORT=8501
STREAMLIT_LOGGER_LEVEL=error
```

### Archivo: `src/config_manager.py`

```python
"""Carga configuración desde .env"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Cargar .env
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

def get_config(key: str, default: str = None, cast_type=str):
    """Obtiene variable de configuración."""
    value = os.getenv(key, default)
    if cast_type == int:
        return int(value) if value else default
    elif cast_type == float:
        return float(value) if value else default
    elif cast_type == bool:
        return value.lower() in ('true', '1', 'yes') if value else default
    return value

# Uso:
# CONF_THRESHOLD = get_config("CONF_THRESHOLD", "0.10", float)
```

---

## Resumen de Cambios

| Cambio | Archivo | Esfuerzo | Beneficio |
|--------|---------|----------|-----------|
| Excepciones | `src/exceptions.py` | 1h | Error handling consistente |
| Logging | `src/logging_config.py` | 1h | Debugging y monitoreo |
| Detector mejorado | `src/detector.py` | 2h | Robustez |
| Requirements fixed | `requirements.txt` | 30m | Reproducibilidad |
| Tests | `tests/` | 3h | Confianza en cambios |
| Session persistence | `src/session_manager.py` | 2h | Continuidad |
| Configuración | `.env` + `src/config_manager.py` | 1h | Seguridad |
| **TOTAL** | | **10.5h** | **Proyecto production-ready** |

---

**Próximos Pasos**:
1. Aplicar excepciones a todos los módulos (`embedder.py`, `stats_extractor.py`, etc)
2. Agregar tipo hints completos
3. Implementar más tests
4. Configurar GitHub Actions para CI/CD

