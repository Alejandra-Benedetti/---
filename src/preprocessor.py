import cv2
import numpy as np
import random
from pathlib import Path


class ImagePreprocessor:
    """CLAHE, denoising y corrección de orientación por líneas de Hough."""

    def preprocess(self, img_bgr: np.ndarray,
                   use_clahe: bool = True,
                   use_denoise: bool = True,
                   use_rotation: bool = False) -> np.ndarray:
        img = img_bgr.copy()
        if use_clahe:
            img = self._clahe(img)
        if use_denoise:
            img = cv2.bilateralFilter(img, 9, 75, 75)
        if use_rotation:
            img = self._correct_rotation(img)
        return img

    def _clahe(self, img_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _correct_rotation(self, img_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100,
                                minLineLength=100, maxLineGap=10)
        if lines is None:
            return img_bgr

        angles = []
        for ln in lines:
            x1, y1, x2, y2 = ln[0]
            a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if abs(a) < 45:
                angles.append(a)

        if not angles or abs(float(np.median(angles))) < 1.0:
            return img_bgr

        angle = float(np.median(angles))
        h, w = img_bgr.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(img_bgr, M, (w, h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)


class DataAugmentor:
    """9 variantes aumentadas por imagen: rotaciones, flip, brillo, perspectiva, crop."""

    def augment(self, img_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
        h, w = img_bgr.shape[:2]
        result = [("original", img_bgr.copy())]

        # Rotaciones ±90° y 180°
        for angle in [90, -90, 180]:
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            result.append((f"rot{angle:+d}", cv2.warpAffine(img_bgr, M, (w, h))))

        # Flip horizontal
        result.append(("hflip", cv2.flip(img_bgr, 1)))

        # Brillo/contraste alto y bajo
        result.append(("bright+", cv2.convertScaleAbs(img_bgr, alpha=1.3, beta=20)))
        result.append(("bright-", cv2.convertScaleAbs(img_bgr, alpha=0.7, beta=-20)))

        # Perspectiva aleatoria (desplazamiento máx. 5%)
        off = max(1, int(min(w, h) * 0.05))
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([
            [random.randint(0, off), random.randint(0, off)],
            [w - random.randint(0, off), random.randint(0, off)],
            [w - random.randint(0, off), h - random.randint(0, off)],
            [random.randint(0, off), h - random.randint(0, off)],
        ])
        M_p = cv2.getPerspectiveTransform(src, dst)
        result.append(("perspective", cv2.warpPerspective(img_bgr, M_p, (w, h))))

        # Random crop 80% → resize al tamaño original
        ch, cw = int(h * 0.8), int(w * 0.8)
        y0 = random.randint(0, max(1, h - ch))
        x0 = random.randint(0, max(1, w - cw))
        crop = cv2.resize(img_bgr[y0:y0 + ch, x0:x0 + cw], (w, h),
                          interpolation=cv2.INTER_LINEAR)
        result.append(("crop", crop))

        return result  # 9 variantes
