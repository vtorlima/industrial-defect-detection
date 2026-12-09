"""Modelo de referência do normal (Fase 3): alinhamento, média e desvio por pixel, mapa de anomalia.

Ideia: com a garrafa sempre centrada e de cima, "defeito" = desvio do padrão normal
naquela posição. A diferença é dividida pela variação natural de cada pixel:

    z(x, y) = |I(x, y) - mu(x, y)| / (sigma(x, y) + eps)

Assim os anéis, que variam muito entre garrafas boas (Fase 1), pesam menos que o
fundo, que quase não varia. eps evita divisão por zero no fundo branco e impede
que pixels quase constantes gerem z enorme por diferenças de 1 nível.

Centro da garrafa (Fase 5a). O alinhamento precisa do centro de cada garrafa. Há
duas formas de medi-lo: o centroide do objeto separado por Otsu (`object_disk`,
usado desde a Fase 3) e o círculo da silhueta pela transformada de Hough
(`find_center`), proposta pelo professor por não se deslocar com uma mancha.
Desde a Fase 5c, o pipeline usa o Hough na imagem original seguido de um ajuste
fino do círculo (`center_at_size`); o Otsu fica como plano B.

Zonas da garrafa (Fase 5a). Depois de alinhar, os anéis caem no mesmo raio em todas
as garrafas, e na garrafa média eles são nítidos. O perfil radial do gradiente de mu
(a mediana da magnitude do gradiente em cada anel de 1 px, uma votação por raio com
o centro já conhecido) tem picos nos anéis e trechos calmos entre as famílias de
anéis. Cada trecho calmo separa duas zonas, e as zonas ficam fixas, como a ROI.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .preprocess import denoise, sobel_magnitude
from .stats import object_disk


def translate(img: np.ndarray, dx: float, dy: float, is_mask: bool = False) -> np.ndarray:
    """Desloca a imagem (dx, dy) pixels. Subpixel com interpolação bilinear;
    máscaras com vizinho mais próximo para continuarem binárias. A borda que entra
    é preenchida com branco (cor do fundo) ou 0 (máscara)."""
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = img.shape[:2]
    if is_mask:
        return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def align_to(gray: np.ndarray, target: tuple[float, float], mask: np.ndarray | None = None):
    """Translada a imagem (e a máscara, se dada) para o centro da garrafa coincidir com `target`.

    Devolve (imagem_alinhada, mascara_alinhada_ou_None, (dx, dy)).
    """
    cx, cy, _ = object_disk(gray)
    dx, dy = target[0] - cx, target[1] - cy
    out_mask = translate(mask, dx, dy, is_mask=True) if mask is not None else None
    return translate(gray, dx, dy), out_mask, (dx, dy)


def find_center(gray: np.ndarray, sigma: float, dp: float, param1: float, param2: float,
                radius_lo: float, radius_hi: float, refine_band: float = 0.0,
                canny: tuple[float, float] = (30, 50), refine_iters: int = 3) -> tuple[float, float, float, str]:
    """Centro (x, y) e raio da silhueta da garrafa por Hough de círculos, com plano B.

    Ordem: Gaussiano de desvio `sigma` -> HoughCircles (método do gradiente). O raio
    procurado fica em [radius_lo, radius_hi] x o raio equivalente do Otsu, para o Hough
    achar só a silhueta externa, e não os anéis internos. Tudo na escala da imagem dada.

    param1 = limiar alto do Canny interno do OpenCV; param2 = votos mínimos no
    acumulador. dp = resolução do acumulador (1 = a da imagem).

    refine_band > 0: depois do Hough, ajusta um círculo (`refine_circle`) às bordas do
    Canny a menos de refine_band pixels do círculo achado. O Hough dá o círculo certo
    em passos de 1 pixel; o ajuste leva o centro para frações de pixel.

    Plano B: sem círculo, devolve o centroide do Otsu. O 4º valor diz qual método
    deu o centro ("hough", "hough_ajustado" ou "otsu_fallback").
    """
    ox, oy, orad = object_disk(gray)
    blurred = denoise(gray, "gaussian", sigma=sigma)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=dp, minDist=max(gray.shape),
        param1=param1, param2=param2,
        minRadius=int(np.floor(orad * radius_lo)), maxRadius=int(np.ceil(orad * radius_hi)),
    )
    if circles is None:
        return ox, oy, orad, "otsu_fallback"
    cx, cy, r = (float(v) for v in circles[0][0])
    if refine_band <= 0:
        return cx, cy, r, "hough"
    cx, cy, r = refine_circle(blurred, (cx, cy, r), refine_band, canny, refine_iters)
    return cx, cy, r, "hough_ajustado"


def refine_circle(blurred: np.ndarray, circle: tuple[float, float, float], band: float,
                  canny: tuple[float, float], iters: int) -> tuple[float, float, float]:
    """Ajuste de círculo por mínimos quadrados (método de Kasa) às bordas perto de `circle`.

    Bordas = Canny(canny[0], canny[1]) da imagem já suavizada. A cada iteração ficam só as
    bordas a menos de `band` pixels do círculo atual, e o círculo é reajustado a elas:
    x^2 + y^2 = 2 a x + 2 b y + c, linear em (a, b, c), com raio sqrt(c + a^2 + b^2).
    Uma faixa estreita deixa de fora os anéis internos, que estão alguns pixels para dentro.
    """
    edges = cv2.Canny(blurred.astype(np.uint8) if blurred.dtype != np.uint8 else blurred, canny[0], canny[1])
    ys, xs = np.nonzero(edges)
    xs, ys = xs.astype(np.float64), ys.astype(np.float64)
    cx, cy, r = circle
    for _ in range(iters):
        sel = np.abs(np.hypot(xs - cx, ys - cy) - r) < band
        if sel.sum() < 50:
            break
        a = np.column_stack([2 * xs[sel], 2 * ys[sel], np.ones(sel.sum())])
        cx, cy, c = np.linalg.lstsq(a, xs[sel] ** 2 + ys[sel] ** 2, rcond=None)[0]
        r = float(np.sqrt(c + cx ** 2 + cy ** 2))
    return float(cx), float(cy), r


def center_at_size(full_gray: np.ndarray, size: int, params: dict) -> tuple[float, float, float, str]:
    """`find_center` na imagem original e o resultado convertido para a imagem de `size` px.

    Os parâmetros de `params` estão na escala da imagem original. A conversão de
    coordenadas segue a do cv2.resize: centro de pixel x -> (x + 0,5) / k - 0,5.
    """
    k = full_gray.shape[0] / size
    cx, cy, r, method = find_center(full_gray, **params)
    return (cx + 0.5) / k - 0.5, (cy + 0.5) / k - 0.5, r / k, method


def circular_roi(shape: tuple[int, int], center: tuple[float, float], radius: float) -> np.ndarray:
    """Máscara uint8 {0, 1} de um disco."""
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    return (np.hypot(xx - center[0], yy - center[1]) <= radius).astype(np.uint8)


@dataclass
class ReferenceModel:
    """Média e desvio por pixel das garrafas boas de referência, já alinhadas."""

    mean: np.ndarray
    std: np.ndarray
    center: tuple[float, float]
    radius: float
    roi: np.ndarray
    eps: float

    @classmethod
    def fit(cls, images: np.ndarray, center: tuple[float, float], radius: float, roi_frac: float, eps: float):
        """images: pilha (n, h, w) em cinza, float, já alinhadas em `center`."""
        images = np.asarray(images, dtype=np.float64)
        roi = circular_roi(images.shape[1:], center, roi_frac * radius)
        return cls(images.mean(0), images.std(0), center, radius, roi, eps)

    def anomaly_map(self, gray: np.ndarray) -> np.ndarray:
        """Mapa z da imagem (já alinhada), zerado fora da ROI. Vetorizado: sem loops."""
        z = np.abs(gray.astype(np.float64) - self.mean) / (self.std + self.eps)
        return z * self.roi

    def leave_one_out(self, images: np.ndarray, i: int) -> "ReferenceModel":
        """O mesmo modelo refeito sem a imagem i da pilha `images` com que foi ajustado (Fase 6c).

        Serve para tratar uma garrafa de referência como garrafa boa "nova". A média e o desvio
        (populacional, como em `fit`) saem das somas, sem refazer a pilha inteira:
        média' = (n·média − x) / (n − 1);  var' = (n·(var + média²) − x²) / (n − 1) − média'².
        """
        n = len(images)
        x = np.asarray(images[i], dtype=np.float64)
        mean = (n * self.mean - x) / (n - 1)
        var = (n * (self.std ** 2 + self.mean ** 2) - x ** 2) / (n - 1) - mean ** 2
        return ReferenceModel(mean, np.sqrt(np.maximum(var, 0.0)), self.center, self.radius, self.roi, self.eps)


def otsu_threshold(values: np.ndarray, bins: int = 256, value_range: tuple[float, float] | None = None) -> float:
    """Otsu implementado à mão (exercício da disciplina).

    Escolhe o corte que maximiza a variância entre classes
        sigma_B^2(k) = [mu_T w0(k) - mu(k)]^2 / (w0(k) [1 - w0(k)])
    com w0 = probabilidade acumulada e mu = média acumulada até a faixa k.

    Convenção: primeiro plano = valores >= limiar devolvido. Para uint8 com
    bins=256 e value_range=(0, 256), o resultado é o limiar do cv2.THRESH_OTSU + 1
    (o OpenCV marca valores > t; aqui marcamos >= t + 1, que é o mesmo conjunto).
    Funciona também com valores reais, como o mapa z.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    if value_range is None:
        value_range = (float(values.min()), float(values.max()))
    hist, edges = np.histogram(values, bins=bins, range=value_range)
    p = hist / hist.sum()
    levels = edges[:-1]                     # valor representativo de cada faixa
    w0 = np.cumsum(p)                       # peso da classe "abaixo do corte"
    mu = np.cumsum(p * levels)              # média acumulada (não normalizada)
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = (mu_t * w0 - mu) ** 2 / (w0 * (1.0 - w0))
    sigma_b2[~np.isfinite(sigma_b2)] = 0.0
    return float(edges[int(np.argmax(sigma_b2)) + 1])


def radial_gradient_profile(img: np.ndarray, center: tuple[float, float], n_bins: int) -> np.ndarray:
    """Mediana da magnitude do gradiente (Sobel) em cada anel [r, r + 1) px ao redor de `center`.

    A mediana, e não a média, para um reflexo num trecho do anel não criar um pico.
    """
    grad = sobel_magnitude(np.asarray(img, dtype=np.float32))
    h, w = img.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(xx - center[0], yy - center[1]).astype(int)
    return np.array([np.median(grad[r == i]) if (r == i).any() else np.nan for i in range(n_bins)])


def ring_radii(profile: np.ndarray, quiet: float) -> list[float]:
    """Raios (centro do anel de 1 px) dos máximos locais do perfil acima de `quiet`."""
    p = np.nan_to_num(profile, nan=0.0)
    return [i + 0.5 for i in range(1, len(p) - 1) if p[i] >= quiet and p[i] >= p[i - 1] and p[i] > p[i + 1]]


def zone_edges(profile: np.ndarray, quiet: float, min_px: int, r_max: float) -> list[float]:
    """Fronteiras entre zonas: uma por trecho calmo do perfil.

    Trecho calmo = pelo menos `min_px` anéis seguidos com gradiente abaixo de `quiet`,
    começando antes de `r_max` (a borda da ROI). Entre duas famílias de anéis, a
    fronteira fica no anel de gradiente mínimo do trecho, onde a garrafa muda menos.
    O trecho que começa no centro (o fundo liso) não tem anel do lado de dentro: a
    fronteira fica no fim dele, onde começa o primeiro anel.
    """
    calm = np.nan_to_num(profile, nan=np.inf) < quiet
    edges, i = [], 0
    while i < len(calm):
        if not calm[i]:
            i += 1
            continue
        j = i
        while j < len(calm) and calm[j]:
            j += 1
        if j - i >= min_px and i < r_max:
            edges.append(float(j) if i == 0 else i + int(np.argmin(profile[i:j])) + 0.5)
        i = j
    return [e for e in edges if e < r_max]


def zone_map(shape: tuple[int, int], center: tuple[float, float], edges: list[float]) -> np.ndarray:
    """Mapa int de zonas: 0 para r < edges[0], 1 entre edges[0] e edges[1], e assim por diante."""
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    return np.digitize(np.hypot(xx - center[0], yy - center[1]), edges).astype(np.int8)
