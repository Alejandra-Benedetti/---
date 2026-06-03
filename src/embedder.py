import re
import warnings
import logging
import numpy as np
from pathlib import Path
from PIL import Image
from config import SIGLIP_MODEL, CACHE_DIR

def _safe_stem(s):
    return re.sub(r"[^A-Za-z0-9\-_.]", "_", s)


warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
logging.getLogger("transformers").setLevel(logging.ERROR)


def _to_numpy(feats) -> np.ndarray:
    """Extrae el tensor numpy de un output de transformers (tensor o ModelOutput)."""
    import torch
    if isinstance(feats, torch.Tensor):
        return feats.squeeze().cpu().numpy()
    # BaseModelOutputWithPooling / ImageFeatures / etc.
    if hasattr(feats, "image_embeds") and feats.image_embeds is not None:
        return feats.image_embeds.squeeze().cpu().numpy()
    if hasattr(feats, "text_embeds") and feats.text_embeds is not None:
        return feats.text_embeds.squeeze().cpu().numpy()
    if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
        return feats.pooler_output.squeeze().cpu().numpy()
    if hasattr(feats, "last_hidden_state"):
        return feats.last_hidden_state[:, 0].squeeze().cpu().numpy()
    # Último recurso: tomar el primer elemento
    return feats[0].squeeze().cpu().numpy()


def _to_numpy_batch(feats) -> np.ndarray:
    """Igual que _to_numpy pero mantiene la dimensión batch (N, D)."""
    import torch
    if isinstance(feats, torch.Tensor):
        return feats.cpu().numpy()
    if hasattr(feats, "image_embeds") and feats.image_embeds is not None:
        return feats.image_embeds.cpu().numpy()
    if hasattr(feats, "text_embeds") and feats.text_embeds is not None:
        return feats.text_embeds.cpu().numpy()
    if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
        return feats.pooler_output.cpu().numpy()
    if hasattr(feats, "last_hidden_state"):
        return feats.last_hidden_state[:, 0].cpu().numpy()
    return feats[0].cpu().numpy()


class VisualEmbedder:
    def __init__(self, model_name=SIGLIP_MODEL):
        self._processor = None
        self._model = None
        self.model_name = model_name

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoProcessor, AutoModel
            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
            self._model.eval()

    def embed_image(self, image_path: str | Path) -> np.ndarray:
        import torch
        image_path = Path(image_path)
        cache_file = CACHE_DIR / f"emb_{_safe_stem(image_path.stem)}.npy"
        if cache_file.exists():
            return np.load(str(cache_file))
        self._load()
        img = Image.open(image_path).convert("RGB")
        inputs = self._processor(images=img, return_tensors="pt")
        with torch.no_grad():
            emb = _to_numpy(self._model.get_image_features(**inputs))
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        np.save(str(cache_file), emb)
        return emb

    def embed_batch(self, image_paths: list, progress_cb=None) -> np.ndarray:
        embs = []
        for i, p in enumerate(image_paths):
            embs.append(self.embed_image(p))
            if progress_cb:
                progress_cb(i + 1, len(image_paths))
        return np.array(embs)

    def embed_text(self, text: str) -> np.ndarray:
        import torch
        self._load()
        inputs = self._processor(text=[text], return_tensors="pt", padding=True)
        with torch.no_grad():
            emb = _to_numpy(self._model.get_text_features(**inputs))
        return emb / (np.linalg.norm(emb) + 1e-8)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        import torch
        self._load()
        inputs = self._processor(text=texts, return_tensors="pt", padding=True)
        with torch.no_grad():
            feats = _to_numpy_batch(self._model.get_text_features(**inputs))
        feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
        return feats

    def embed_array(self, img_bgr: np.ndarray) -> np.ndarray:
        import torch
        import cv2
        self._load()
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img_rgb)
        inputs = self._processor(images=pil, return_tensors="pt")
        with torch.no_grad():
            emb = _to_numpy(self._model.get_image_features(**inputs))
        return emb / (np.linalg.norm(emb) + 1e-8)
