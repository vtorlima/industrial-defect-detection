"""Segmentação (Fase 5, Experimento 1): do mapa de evidência à máscara binária do defeito.

Pergunta do experimento: é preciso um modelo do normal, ou o defeito se destaca dentro
da própria imagem?

Método A — referência + limiar. O mapa z (Fases 3 e 4) compara cada pixel com a média
e o desvio das garrafas boas; o limiar vem só das boas de calibração.
  limiar único    um percentil de z na ROI inteira (Fase 3)
  limiar por zona o mesmo percentil, dentro de cada zona da garrafa (Fase 5a)
  histerese       sementes acima do limiar; cresce pelos vizinhos acima de um limiar
                  menor, como no Canny (Guia Segmentação). Recupera a parte do defeito
                  que fica entre os dois limiares, sem criar componentes novos

Método B — K-means dentro da própria imagem, sem referência. Cada pixel da ROI vira
um vetor (L, a, b, desvio local de L, raio normalizado); o K-means agrupa os pixels,
e um grupo é defeito quando o seu centro fica longe de todos os centros vistos nas
garrafas boas de referência. A distância de corte vem das boas de calibração.
"""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .reference import otsu_threshold


# --- Método A -------------------------------------------------------------------------

def calibrate_threshold(maps: list[np.ndarray], roi: np.ndarray, percentile: float | list[float],
                        zones: np.ndarray | None = None) -> tuple[np.ndarray, list[float]]:
    """Limiar = percentil dos mapas das boas de calibração, na ROI inteira ou zona a zona.

    Com `zones`, `percentile` pode ser um número (o mesmo em todas as zonas) ou uma lista
    com um percentil por zona, na ordem das zonas (Fase 6b).

    Devolve o limiar como mapa (mesmo formato da imagem, para comparar pixel a pixel) e
    a lista de valores (um, ou um por zona, na ordem das zonas).
    """
    r = roi > 0
    stack = np.stack(maps)
    if zones is None:
        t = float(np.percentile(stack[:, r], percentile))
        return np.full(roi.shape, t), [t]
    n_zones = int(zones[r].max()) + 1
    per_zone = list(percentile) if np.ndim(percentile) else [percentile] * n_zones
    if len(per_zone) != n_zones:
        raise ValueError(f"{len(per_zone)} percentis para {n_zones} zonas")
    values, thr = [], np.full(roi.shape, np.inf)
    for z in range(n_zones):
        sel = r & (zones == z)
        t = float(np.percentile(stack[:, sel], per_zone[z]))
        thr[zones == z] = t
        values.append(t)
    return thr, values


def zone_mean_std_threshold(maps: list[np.ndarray], roi: np.ndarray, zones: np.ndarray,
                            k: float) -> tuple[np.ndarray, list[float], list[float], list[float]]:
    """Limiar paramétrico por zona: média + k desvios dos mapas das boas de calibração.

    Devolve o limiar como mapa, os limiares, as médias e os desvios (um por zona).
    """
    r = roi > 0
    stack = np.stack(maps)
    thr, vals, means, stds = np.full(roi.shape, np.inf), [], [], []
    for z in range(int(zones[r].max()) + 1):
        sel = r & (zones == z)
        v = stack[:, sel]
        m, s = float(v.mean()), float(v.std())
        thr[zones == z] = m + k * s
        vals.append(m + k * s)
        means.append(m)
        stds.append(s)
    return thr, vals, means, stds


def otsu_by_zone(d: np.ndarray, roi: np.ndarray, zones: np.ndarray) -> np.ndarray:
    """Máscara uint8: em cada zona, os pixels acima do limiar de Otsu dos valores daquela zona, nesta imagem.

    O Otsu supõe dois grupos (normal e defeito) em cada zona; numa zona sem defeito, ele
    separa a própria variação normal em dois.
    """
    r = roi > 0
    out = np.zeros(roi.shape, np.uint8)
    for z in range(int(zones[r].max()) + 1):
        sel = r & (zones == z)
        t = otsu_threshold(d[sel])
        out[sel & (d >= t)] = 1
    return out


def hysteresis(z: np.ndarray, high: np.ndarray | float, low: np.ndarray | float, roi: np.ndarray) -> np.ndarray:
    """Máscara uint8: componentes (vizinhança 8) de z >= low que contêm algum pixel z >= high.

    high e low podem ser números ou mapas (limiar por zona). Com low = high, é o limiar simples.
    """
    r = roi > 0
    cand = ((z >= low) & r).astype(np.uint8)
    seeds = (z >= high) & r
    n, labels = cv2.connectedComponents(cand, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(labels[seeds])] = True
    keep[0] = False  # rótulo 0 = fora dos candidatos
    return keep[labels].astype(np.uint8)


# --- Morfologia (Fase 6) --------------------------------------------------------------

def disk(r: int) -> np.ndarray:
    """Elemento estruturante: disco de raio r (diâmetro 2r + 1)."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def clean_mask(mask: np.ndarray, roi: np.ndarray, open_r: int = 0, close_r: int = 0, min_area: int = 0) -> np.ndarray:
    """Limpa a máscara, nesta ordem (Guia Morfologia):

    1. abertura com disco de raio open_r: apaga estruturas mais finas que 2 open_r + 1 px
       (arcos finos ao longo dos anéis, pontos de reflexo);
    2. fechamento com disco de raio close_r: une fragmentos e fecha buracos menores que
       2 close_r + 1 px (pedaços da mesma quebra);
    3. remoção dos componentes conexos (vizinhança 8) com menos de min_area pixels.
    Raio 0 ou área 0 = operação desligada. A saída fica restrita à ROI.
    """
    m = (mask > 0).astype(np.uint8)
    if open_r:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(open_r))
    if close_r:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(close_r))
    m &= (roi > 0).astype(np.uint8)
    if min_area:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area
        keep[0] = False
        m = keep[labels].astype(np.uint8)
    return m


def radial_thickness(component: np.ndarray, center: tuple[float, float], q: tuple[float, float]) -> float:
    """Espessura radial de um componente: percentil q[1] − percentil q[0] da distância dos seus
    pixels ao centro da garrafa (Fase 6c). Um arco que segue um anel tem espessura de poucos
    pixels; uma quebra atravessa vários raios. Os percentis ignoram pontas soltas do contorno."""
    ys, xs = np.nonzero(component)
    if len(ys) == 0:
        return 0.0
    r = np.hypot(xs - center[0], ys - center[1])
    return float(np.percentile(r, q[1]) - np.percentile(r, q[0]))


def remove_thin_arcs(mask: np.ndarray, center: tuple[float, float], max_thickness: float,
                     q: tuple[float, float] = (10, 90)) -> tuple[np.ndarray, list[float]]:
    """Apaga os componentes (vizinhança 8) com espessura radial < max_thickness: os reflexos
    finos ao longo dos anéis (Fase 6c). max_thickness = 0 desliga o filtro.

    Devolve a máscara filtrada e a espessura de cada componente, removido ou não.
    """
    m = (mask > 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(m, connectivity=8)
    thick = [radial_thickness(labels == k, center, q) for k in range(1, n)]
    if not max_thickness:
        return m, thick
    keep = np.array([False] + [t >= max_thickness for t in thick])
    return keep[labels].astype(np.uint8), thick


# --- Método B -------------------------------------------------------------------------

def pixel_features(lab: np.ndarray, rnorm: np.ndarray, roi: np.ndarray, std_px: int) -> np.ndarray:
    """Vetores (n_pixels_da_ROI, 5): L, a, b, desvio local de L numa janela std_px x std_px, raio.

    lab: imagem Lab do OpenCV (float); rnorm: distância ao centro / raio da garrafa.
    O desvio local é a textura: sqrt(E[L^2] - E[L]^2) na janela.
    """
    L = lab[..., 0].astype(np.float64)
    k = (std_px, std_px)
    local_std = np.sqrt(np.maximum(cv2.blur(L * L, k) - cv2.blur(L, k) ** 2, 0.0))
    r = roi > 0
    return np.column_stack([lab[..., 0][r], lab[..., 1][r], lab[..., 2][r], local_std[r], rnorm[r]]).astype(np.float64)


def kmeans_centers(feats: np.ndarray, k: int, seed: int, n_init: int, fit_stride: int) -> tuple[np.ndarray, np.ndarray]:
    """K-means nos vetores já padronizados. Ajusta em 1 de cada `fit_stride` pixels e rotula todos.

    Devolve (centros k x d, rótulo de cada pixel).
    """
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(feats[::fit_stride])
    return km.cluster_centers_, km.predict(feats)


def center_distance(centers: np.ndarray, ref_centers: np.ndarray) -> np.ndarray:
    """Distância de cada centro ao centro de referência mais próximo (uma por grupo)."""
    d = np.linalg.norm(centers[:, None, :] - ref_centers[None, :, :], axis=2)
    return d.min(axis=1)


def clusters_to_mask(labels: np.ndarray, defect: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Máscara uint8 com os pixels da ROI cujos grupos estão marcados em `defect` (bool por grupo)."""
    out = np.zeros(roi.shape, np.uint8)
    out[roi > 0] = defect[labels].astype(np.uint8)
    return out
