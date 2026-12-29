import cv2
import numpy as np
from sklearn.cluster import KMeans


def clean(mask):
    """Hapus noise kecil tanpa mengubah bentuk objek sampah secara berlebihan."""
    mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)[1]
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    min_area = max(8, int(mask.size * 0.0003))
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    result = np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)
    return result, len(keep)


def _border_fraction(mask):
    h, w = mask.shape
    border = np.zeros_like(mask, dtype=bool)
    t = max(1, int(min(h, w) * 0.015))
    border[:t, :] = True
    border[-t:, :] = True
    border[:, :t] = True
    border[:, -t:] = True
    fg = mask > 127
    return float(np.count_nonzero(fg & border) / max(1, np.count_nonzero(fg)))


def otsu(enhanced, color_space="hsv"):
    """Otsu multi-kanal: pilih kandidat outlier berwarna yang kecil, padat, dan kontras."""
    h, w = enhanced.shape[:2]
    lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)

    if color_space == "gray":
        channels = [cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)]
    else:
        channels = [hsv[:, :, 1], lab[:, :, 1], lab[:, :, 2], cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)]

    candidates = []
    for channel in channels:
        if channel.min() == channel.max():
            continue
        _, low = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants = (low, 255 - low)
        for mask in variants:
            area = np.count_nonzero(mask) / mask.size
            if 0.0005 <= area <= 0.55:
                candidates.append(mask)

    if not candidates:
        return np.zeros((h, w), np.uint8)

    # Warna median dari pinggir citra mewakili latar air yang dominan.
    border = max(1, int(min(h, w) * 0.05))
    edge = np.zeros((h, w), dtype=bool)
    edge[:border, :] = True
    edge[-border:, :] = True
    edge[:, :border] = True
    edge[:, -border:] = True
    reference = np.median(lab[edge].reshape(-1, 3), axis=0)

    best_mask = candidates[0]
    best_score = -1e9
    for mask in candidates:
        fg = mask > 127
        area = np.count_nonzero(fg) / fg.size
        if not np.any(fg):
            continue
        contrast = float(np.mean(np.linalg.norm(lab[fg].astype(np.float32) - reference, axis=1)))
        border_ratio = _border_fraction(mask)
        # Penalti kandidat terlalu luas atau melekat kuat pada seluruh pinggir citra.
        score = contrast * (1.0 - border_ratio) - 55.0 * area
        if score > best_score:
            best_score = score
            best_mask = mask

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(best_mask, cv2.MORPH_CLOSE, kernel)


def kmeans(features, k=4):
    """K-Means berbasis warna HSV yang memilih cluster paling kontras dari latar."""
    pixels = features.reshape(-1, 3)
    unique = np.unique(pixels[::10].round(4), axis=0)
    k = min(k, len(unique), len(pixels))
    if k < 2:
        return np.zeros(features.shape[:2], np.uint8)

    sample = pixels[::4]
    model = KMeans(n_clusters=k, n_init=8, random_state=42).fit(sample)
    labels = model.predict(pixels).reshape(features.shape[:2])

    h, w = labels.shape
    border = max(1, int(min(h, w) * 0.05))
    edge_labels = np.concatenate((labels[:border].ravel(), labels[-border:].ravel(),
                                   labels[:, :border].ravel(), labels[:, -border:].ravel()))

    counts = np.bincount(labels.ravel(), minlength=k)
    edge_counts = np.bincount(edge_labels, minlength=k)
    share = counts / labels.size

    # Cluster latar = cluster paling dominan di pinggir citra.
    background = int(np.argmax(edge_counts / max(1, len(edge_labels)) + share * 0.15))

    lab_pixels = features.reshape(-1, 3)
    target = background
    best_score = -1e9
    for cluster in range(k):
        if cluster == background:
            continue
        area = share[cluster]
        if area < 0.0005 or area > 0.60:
            continue
        mask = labels == cluster
        contrast = float(np.linalg.norm(model.cluster_centers_[cluster] -
                                        model.cluster_centers_[background]))
        border_ratio = _border_fraction(mask.astype(np.uint8) * 255)
        score = contrast * (1.0 - border_ratio) - area * 0.35
        if score > best_score:
            best_score = score
            target = cluster

    # Jika tidak ada cluster kandidat yang layak, fallback cluster paling kontras.
    if target == background:
        distances = np.linalg.norm(model.cluster_centers_ - model.cluster_centers_[background], axis=1)
        eligible = [(i, share[i]) for i in range(k) if i != background and 0.0005 <= share[i] <= 0.60]
        if eligible:
            target = max(eligible, key=lambda x: distances[x[0]] * (1 - x[1]))[0]

    return (labels == target).astype(np.uint8) * 255
