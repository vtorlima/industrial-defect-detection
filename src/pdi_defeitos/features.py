"""Atributos (Fase 8): cada imagem vira uma linha de números com significado físico.

Os atributos são medidos sobre a máscara PREVISTA (nunca a verdadeira, exceto no teste do
oráculo da Fase 10). Toda função recebe arrays já alinhados ao centro médio da garrafa e
devolve um dicionário {nome: valor}, com o prefixo do grupo:

  pre_  máscara depois da histerese, antes da limpeza (binário: reflexo × defeito)
  geo_  geometria do maior componente da máscara final, em coordenadas da garrafa (raio e
        ângulo a partir do centro), e contagens (nº de componentes, área total, máscara vazia)
  int_  intensidade relativa à garrafa média (I − μ), cor (a, b do Lab relativos à média) e
        força da evidência (z)
  tex_  textura: gradiente relativo ao normal, entropia do LBP, GLCM
  cnt_  contorno: os 7 momentos de Hu, em escala log

Nenhuma função escolhe nada: os parâmetros vêm de cfg["features"] (config.yaml).
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.measure import regionprops

from .io import load_sample
from .reference import translate
from .segment import radial_thickness

GEO_KEYS = ["geo_area", "geo_area_total", "geo_n_comp", "geo_mascara_vazia", "geo_r_int", "geo_r_ext",
            "geo_espessura", "geo_r_centroide", "geo_ext_angular", "geo_ori_radial", "geo_zona",
            "geo_solidez", "geo_excentricidade"]
CNT_KEYS = [f"cnt_hu{i}" for i in range(1, 8)]


# --- Componentes ----------------------------------------------------------------------

def components(mask: np.ndarray) -> list[np.ndarray]:
    """Componentes conexos (vizinhança 8) como máscaras booleanas, do maior para o menor."""
    n, lab = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)
    comps = [lab == k for k in range(1, n)]
    return sorted(comps, key=lambda c: -int(c.sum()))


def window_at_max(z: np.ndarray, roi: np.ndarray, r: int) -> np.ndarray:
    """Disco de raio r em volta do pixel de maior z dentro da ROI (região usada quando a máscara
    final sai vazia), recortado à ROI."""
    zz = np.where(roi > 0, z, -np.inf)
    y, x = np.unravel_index(int(np.argmax(zz)), z.shape)
    win = np.zeros(z.shape, np.uint8)
    cv2.circle(win, (int(x), int(y)), int(r), 1, -1)
    return (win > 0) & (roi > 0)


def ring_around(region: np.ndarray, width: int, roi: np.ndarray) -> np.ndarray:
    """Anel de `width` px em volta da região (dilatação − região), dentro da ROI."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    dil = cv2.dilate(region.astype(np.uint8), k) > 0
    return dil & ~region & (roi > 0)


# --- pre_ -----------------------------------------------------------------------------

def pre_features(pre_mask: np.ndarray, z: np.ndarray, center: tuple[float, float],
                 q: tuple[float, float]) -> dict[str, float]:
    """Bloco pre_: agrega os componentes da máscara de antes da limpeza (a conferência da Fase 8
    mostrou que componentes isolados não separam; agregados por imagem, sim)."""
    cs = components(pre_mask)
    if not cs:
        return {"pre_area_total": 0.0, "pre_area_maior": 0.0, "pre_z_max": 0.0, "pre_esp_max": 0.0,
                "pre_area_topz": 0.0, "pre_esp_topz": 0.0}
    zmax = [float(z[c].max()) for c in cs]
    esp = [radial_thickness(c, center, q) for c in cs]
    top = int(np.argmax(zmax))
    return {"pre_area_total": float(sum(int(c.sum()) for c in cs)), "pre_area_maior": float(cs[0].sum()),
            "pre_z_max": zmax[top], "pre_esp_max": float(max(esp)),
            "pre_area_topz": float(cs[top].sum()), "pre_esp_topz": esp[top]}


# --- geo_ -----------------------------------------------------------------------------

def geometry(mask: np.ndarray, center: tuple[float, float], radius: float, zones: np.ndarray,
             q: tuple[float, float], angular_bins: int) -> dict[str, float]:
    """Bloco geo_ do maior componente. Raios normalizados pelo raio da garrafa.

    r_int, r_ext   percentis q[0] e q[1] da distância ao centro (onde o defeito começa e acaba)
    espessura      r_ext − r_int (a espessura radial da Fase 6c, normalizada)
    ext_angular    fração dos setores angulares ocupados (crescente grande × mancha pequena)
    ori_radial     ângulo entre o eixo maior e a direção radial, em [0°, 90°]: 90° = tangencial
                   (segue o anel), 0° = radial (atravessa os anéis)
    zona           zona da garrafa (Fase 5a) em que cai o centroide
    """
    cs = components(mask)
    if not cs:
        return {k: (1.0 if k == "geo_mascara_vazia" else 0.0) for k in GEO_KEYS}
    c = cs[0]
    ys, xs = np.nonzero(c)
    r = np.hypot(xs - center[0], ys - center[1])
    theta = np.arctan2(ys - center[1], xs - center[0])
    sectors = np.unique(np.floor((theta + np.pi) / (2 * np.pi) * angular_bins).astype(int) % angular_bins)
    p = regionprops(c.astype(np.uint8))[0]
    cy, cx = p.centroid
    radial = np.array([cx - center[0], cy - center[1]])
    # skimage: orientation = ângulo entre o eixo das linhas e o eixo maior; em (x, y): (sin, cos)
    major = np.array([np.sin(p.orientation), np.cos(p.orientation)])
    nr = np.linalg.norm(radial)
    ori = float(np.degrees(np.arccos(min(1.0, abs(major @ radial) / nr)))) if nr > 0 else 0.0
    r_int, r_ext = np.percentile(r, q[0]), np.percentile(r, q[1])
    return {
        "geo_area": float(c.sum()), "geo_area_total": float(sum(int(k.sum()) for k in cs)),
        "geo_n_comp": float(len(cs)), "geo_mascara_vazia": 0.0,
        "geo_r_int": float(r_int / radius), "geo_r_ext": float(r_ext / radius),
        "geo_espessura": float((r_ext - r_int) / radius), "geo_r_centroide": float(nr / radius),
        "geo_ext_angular": float(len(sectors) / angular_bins), "geo_ori_radial": ori,
        "geo_zona": float(zones[int(round(cy)), int(round(cx))]),
        "geo_solidez": float(p.solidity), "geo_excentricidade": float(p.eccentricity),
    }


# --- int_ -----------------------------------------------------------------------------

def intensity(region: np.ndarray, ring: np.ndarray, diff: np.ndarray, da: np.ndarray, db: np.ndarray,
              z: np.ndarray, bright_delta: float) -> dict[str, float]:
    """Bloco int_. diff = I − μ (cinza filtrado menos a garrafa média), da e db = a e b do Lab
    menos a média da referência. Tudo relativo ao normal: as boas do teste são ~2 níveis mais
    claras, e um valor absoluto misturaria isso com o defeito."""
    d = diff[region]
    contrast = float(d.mean() - diff[ring].mean()) if ring.any() else 0.0
    return {"int_dI_media": float(d.mean()), "int_dI_desvio": float(d.std()),
            "int_contraste_anel": contrast, "int_frac_claros": float((d > bright_delta).mean()),
            "int_da": float(da[region].mean()), "int_db": float(db[region].mean()),
            "int_z_max": float(z[region].max())}


# --- tex_ -----------------------------------------------------------------------------

def glcm_masked(img: np.ndarray, region: np.ndarray, levels: int, distance: int,
                angles_deg: list[float]) -> dict[str, float]:
    """GLCM só com os pares de pixels dentro da região. Os pixels de fora recebem um nível
    reservado (`levels`), cuja linha e coluna são descartadas antes das propriedades. Média dos
    ângulos (invariância à rotação). Região sem nenhum par: tudo 0."""
    q = np.minimum((img.astype(np.float64) * levels / 256).astype(np.int64), levels - 1)
    q = np.where(region, q, levels).astype(np.uint8)
    ys, xs = np.nonzero(region)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = distance
    crop = np.pad(q[y0:y1, x0:x1], pad, constant_values=levels)
    P = graycomatrix(crop, [distance], np.radians(angles_deg), levels=levels + 1, symmetric=True)
    P = P[:levels, :levels].astype(np.float64)
    if P.sum(axis=(0, 1)).min() == 0:
        return {"tex_glcm_contraste": 0.0, "tex_glcm_homogeneidade": 0.0}
    return {"tex_glcm_contraste": float(graycoprops(P, "contrast").mean()),
            "tex_glcm_homogeneidade": float(graycoprops(P, "homogeneity").mean())}


def lbp_entropy(lbp: np.ndarray, region: np.ndarray, P: int) -> float:
    """Entropia (bits) do histograma do LBP uniforme (P + 2 códigos) dentro da região: superfície
    lisa (manchas, vidro inteiro) tem poucos códigos; fratura tem muitos."""
    h = np.bincount(lbp[region].astype(int), minlength=P + 2).astype(np.float64)
    h = h[h > 0] / h.sum()
    return float(-(h * np.log2(h)).sum())


def texture(region: np.ndarray, raw: np.ndarray, lbp: np.ndarray, grad_diff: np.ndarray,
            P: int, glcm: dict) -> dict[str, float]:
    """Bloco tex_. raw = cinza alinhado sem filtro (LBP e GLCM); grad_diff = magnitude do Sobel
    menos a do normal (densidade de bordas além das bordas dos anéis)."""
    return {"tex_grad_rel": float(grad_diff[region].mean()), "tex_lbp_entropia": lbp_entropy(lbp, region, P),
            **glcm_masked(raw, region, glcm["levels"], glcm["distance"], glcm["angles_deg"])}


def lbp_image(raw: np.ndarray, P: int, R: float) -> np.ndarray:
    return local_binary_pattern(raw.astype(np.uint8), P, R, method="uniform")


# --- cnt_ -----------------------------------------------------------------------------

def hu_moments(mask: np.ndarray) -> dict[str, float]:
    """Os 7 momentos de Hu do maior componente, em escala log: sinal(h)·log10|h|. Sem o log, os
    valores vão de 1e-2 a 1e-20 e o SVM os ignora mesmo padronizados. Máscara vazia: zeros."""
    cs = components(mask)
    if not cs:
        return {k: 0.0 for k in CNT_KEYS}
    h = cv2.HuMoments(cv2.moments(cs[0].astype(np.uint8), binaryImage=True)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(h != 0, -np.sign(h) * np.log10(np.abs(h)), 0.0)
    return {k: float(x) for k, x in zip(CNT_KEYS, v)}


# --- Cor ------------------------------------------------------------------------------

def lab_ab(ds, row, size: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Canais a e b do Lab de uma amostra, com o mesmo Gaussiano e o mesmo deslocamento do cinza
    (como no Método B da Fase 5). `row` é a linha da partição; `ds` é o Dataset da pipeline."""
    rgb, _ = load_sample(row, size=size)
    rgb = cv2.GaussianBlur(rgb, (0, 0), sigma)
    dx, dy = ds.shift[row.sample_id]
    lab = cv2.cvtColor(translate(rgb, dx, dy).astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    return lab[..., 1].astype(np.float64), lab[..., 2].astype(np.float64)


# --- Linha completa -------------------------------------------------------------------

def image_features(final: np.ndarray, pre: np.ndarray, z: np.ndarray, diff: np.ndarray,
                   da: np.ndarray, db: np.ndarray, raw: np.ndarray, grad_diff: np.ndarray,
                   roi: np.ndarray, zones: np.ndarray, center: tuple[float, float], radius: float,
                   q: tuple[float, float], fc: dict) -> dict[str, float]:
    """Uma linha de atributos. int_ e tex_ são medidos no maior componente da máscara final ou,
    se ela sai vazia, no disco em volta do pixel de maior z."""
    cs = components(final)
    region = cs[0] if cs else window_at_max(z, roi, fc["empty_window_r"])
    ring = ring_around(region, fc["ring_px"], roi)
    lbp = lbp_image(raw, fc["lbp"]["P"], fc["lbp"]["R"])
    return {**pre_features(pre, z, center, q),
            **geometry(final, center, radius, zones, q, fc["angular_bins"]),
            **intensity(region, ring, diff, da, db, z, fc["bright_delta"]),
            **texture(region, raw, lbp, grad_diff, fc["lbp"]["P"], fc["glcm"]),
            **hu_moments(final)}
