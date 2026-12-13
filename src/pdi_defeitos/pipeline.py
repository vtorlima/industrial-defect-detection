"""Peças compartilhadas pelos scripts a partir da Fase 4: carregar a partição com as
imagens, alinhar e avaliar um mapa de anomalia (ou máscaras prontas, desde a Fase 5)
com o mesmo protocolo para todas as variantes (uma mudança por vez, o resto fixo)."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from . import metrics
from .io import list_samples, load_image, load_sample
from .preprocess import denoise, sobel_magnitude
from .reference import ReferenceModel, center_at_size, circular_roi, translate
from .segment import calibrate_threshold, clean_mask, hysteresis, remove_thin_arcs
from .split import load_partition
from .stats import object_disk


@dataclass
class Dataset:
    """Imagens em cinza (uint8, 256 px, NÃO alinhadas), máscaras GT e o deslocamento
    que alinha cada garrafa ao centro médio da referência (centro por `bottle_center`)."""

    part: pd.DataFrame
    gray: dict[str, np.ndarray]
    gt: dict[str, np.ndarray]
    shift: dict[str, tuple[float, float]]
    target: tuple[float, float]
    radius: float
    roi: np.ndarray = field(repr=False, default=None)

    def ids(self, role: str, label: int | None = None) -> list[str]:
        sel = self.part.role == role
        if label is not None:
            sel &= self.part.label == label
        return self.part.loc[sel, "sample_id"].tolist()

    def aligned(self, img: np.ndarray, sid: str) -> np.ndarray:
        """Translada uma imagem (já filtrada) de `sid` para o centro alvo, em float."""
        dx, dy = self.shift[sid]
        return translate(img, dx, dy).astype(np.float64)

    def aligned_gt(self, sid: str) -> np.ndarray:
        dx, dy = self.shift[sid]
        return translate(self.gt[sid], dx, dy, is_mask=True)


def bottle_center(row, gray: np.ndarray, cfg: dict) -> tuple[float, float, float]:
    """Centro (x, y) da garrafa na imagem `gray` (já reduzida) e raio equivalente do Otsu.

    O método vem de cfg["pipeline"]["center"]: "otsu" (centroide, Fases 3 a 5b) ou
    "hough" (Hough na imagem original + ajuste fino do círculo, Fase 5c, parâmetros em
    cfg["center"]["adotado"]). O raio continua sendo o do Otsu: só o centro muda, e a ROI
    e as zonas mantêm a mesma escala.
    """
    ox, oy, orad = object_disk(gray)
    if cfg["pipeline"]["center"] == "otsu":
        return ox, oy, orad
    full = cv2.cvtColor(load_image(row.image_path), cv2.COLOR_RGB2GRAY)
    cx, cy, _, _ = center_at_size(full, gray.shape[0], cfg["center"]["adotado"])
    return cx, cy, orad


def load_dataset(cfg: dict) -> Dataset:
    size = cfg["image"]["size"]
    part = load_partition(cfg["root"] / "results" / "fase2" / "particao.csv", list_samples(cfg["category_dir"]))
    gray, gt, disk = {}, {}, {}
    for _, row in tqdm(part.iterrows(), total=len(part), desc="carregando"):
        img, mask = load_sample(row, size=size)
        gray[row.sample_id] = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gt[row.sample_id] = mask
        disk[row.sample_id] = bottle_center(row, gray[row.sample_id], cfg)
    ref = part.loc[part.role == "reference", "sample_id"]
    target = tuple(np.mean([disk[i][:2] for i in ref], axis=0))
    radius = float(np.mean([disk[i][2] for i in ref]))
    shift = {sid: (target[0] - d[0], target[1] - d[1]) for sid, d in disk.items()}
    roi = circular_roi((size, size), target, cfg["reference"]["roi_frac"] * radius)
    return Dataset(part, gray, gt, shift, target, radius, roi)


def evaluate_masks(ds: Dataset, masks: dict[str, np.ndarray]) -> dict:
    """Mede máscaras prontas (alinhadas) com o mesmo protocolo para todos os métodos.

    masks: sample_id -> máscara binária, para calibração e desenvolvimento.

    Devolve:
      cal_components, cal_fp_frac  componentes espúrios e fração de pixels FP por boa de calibração
      dice/iou/precision/recall    médias por imagem nas defeituosas do desenvolvimento
      dice_<tipo>                  Dice médio por tipo de defeito
      n_pred_components            componentes previstos por defeituosa do desenvolvimento
    """
    roi = ds.roi > 0
    cal = ds.ids("calibration")
    out = {"cal_components": float(np.mean([metrics.n_components(masks[s].astype(bool) & roi) for s in cal])),
           "cal_fp_frac": float(np.mean([(masks[s].astype(bool) & roi).sum() / roi.sum() for s in cal]))}
    dev = ds.part[ds.part.role == "development"]
    per = pd.DataFrame([{"defect_type": row.defect_type,
                         **metrics.image_metrics((masks[row.sample_id].astype(bool) & roi).astype(np.uint8),
                                                 ds.aligned_gt(row.sample_id), ds.roi)}
                        for row in dev.itertuples()])
    for m in ("dice", "iou", "precision", "recall", "n_pred_components"):
        out[m] = per[m].mean()
    for t, g in per.groupby("defect_type"):
        out[f"dice_{t}"] = g.dice.mean()
    return out


def evaluate_map(ds: Dataset, anomaly: dict[str, np.ndarray], percentile: float,
                 zones: np.ndarray | None = None) -> dict:
    """Protocolo único para comparar mapas de anomalia (sem tocar na avaliação).

    anomaly: sample_id -> mapa (alinhado), para calibração e desenvolvimento.
    Limiar = percentil do mapa nas boas de calibração, na ROI inteira ou, com `zones`
    (mapa int de zonas, Fase 5a), dentro de cada zona.

    Devolve:
      thr                  limiar calibrado (com zonas: tupla, um por zona)
      auroc_<tipo>, auroc  AUROC de pixel nas defeituosas do desenvolvimento (independe do limiar)
      sep                  separação = mediana de z / limiar dentro do defeito (> 1: defeito típico passa)
      dice/precision/recall médias no desenvolvimento com o limiar calibrado
      cal_components       componentes espúrios por imagem boa de calibração (ruído residual)
    """
    roi = ds.roi > 0
    cal = ds.ids("calibration")
    thr_map, values = calibrate_threshold([anomaly[s] for s in cal], ds.roi, percentile, zones)
    out = {"thr": values[0] if zones is None else tuple(values)}
    dev = ds.part[ds.part.role == "development"]
    masks = {s: (anomaly[s] >= thr_map) & roi for s in cal + dev.sample_id.tolist()}
    m = evaluate_masks(ds, masks)
    out["cal_components"] = m["cal_components"]

    zs, ys = [], []
    by_type: dict[str, tuple[list, list]] = {}
    inside = []
    for _, row in dev.iterrows():
        z, g = anomaly[row.sample_id], ds.aligned_gt(row.sample_id)
        zs.append(z[roi])
        ys.append(g[roi] > 0)
        by_type.setdefault(row.defect_type, ([], []))
        by_type[row.defect_type][0].append(z[roi])
        by_type[row.defect_type][1].append(g[roi] > 0)
        sel = (g > 0) & roi
        inside.append(np.median(z[sel] / thr_map[sel]))
    out["auroc"] = roc_auc_score(np.concatenate(ys), np.concatenate(zs))
    for t, (zz, yy) in sorted(by_type.items()):
        out[f"auroc_{t}"] = roc_auc_score(np.concatenate(yy), np.concatenate(zz))
    out["sep"] = float(np.median(inside))
    for k in ("dice", "precision", "recall", "n_pred_components"):
        out[k] = m[k]
    return out


@dataclass
class AnomalyMaps:
    """Mapa z (máximo de intensidade e Sobel, Fase 4) e o que a Fase 8 reaproveita: as imagens
    filtradas e alinhadas e os dois modelos do normal (média por pixel = a garrafa média)."""

    z: dict[str, np.ndarray]
    images: dict[str, np.ndarray]
    grads: dict[str, np.ndarray]
    model: ReferenceModel
    gmodel: ReferenceModel


def anomaly_maps(ds: Dataset, cfg: dict, ids: list[str], leave_one_out: bool = False,
                 use_denoise: bool = True, use_edges: bool = True) -> AnomalyMaps:
    """Mapa z das amostras `ids` com o modelo das 120 de referência (pipeline atual).

    Com leave_one_out, as amostras de referência em `ids` são medidas com o modelo refeito sem
    elas (Fase 6c), como garrafas boas "novas"; sem ele, elas ficam de fora.
    use_denoise=False tira o Gaussiano e use_edges=False tira o mapa do Sobel (fica só o de
    intensidade): servem à ablação da Fase 10.
    """
    pl, rc, ec = cfg["pipeline"], cfg["reference"], cfg["edges"]
    ref = ds.ids("reference")
    todo = list(dict.fromkeys(ref + list(ids)))
    prep = (lambda g: denoise(g, **pl["denoise"])) if use_denoise else (lambda g: g.astype(np.float64))
    images = {s: ds.aligned(prep(ds.gray[s]), s) for s in todo}
    grads = {s: sobel_magnitude(images[s]) for s in todo}
    istack = np.stack([images[s] for s in ref])
    gstack = np.stack([grads[s] for s in ref])
    model = ReferenceModel.fit(istack, ds.target, ds.radius, rc["roi_frac"], rc["eps"])
    gmodel = ReferenceModel.fit(gstack, ds.target, ds.radius, rc["roi_frac"], ec["grad_eps"])
    z, pos = {}, {s: i for i, s in enumerate(ref)}
    for s in ids:
        if s in pos:
            if not leave_one_out:
                continue
            m, g = model.leave_one_out(istack, pos[s]), gmodel.leave_one_out(gstack, pos[s])
        else:
            m, g = model, gmodel
        z[s] = np.maximum(m.anomaly_map(images[s]), g.anomaly_map(grads[s])) if use_edges \
            else m.anomaly_map(images[s])
    return AnomalyMaps(z, images, grads, model, gmodel)


def final_masks(ds: Dataset, cfg: dict, z: dict[str, np.ndarray], cal_z: list[np.ndarray],
                zones: np.ndarray | None, percentiles: dict | None = None, use_hysteresis: bool = True,
                use_morphology: bool = True, use_thin_arcs: bool = True
                ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Máscaras do pipeline atual para cada mapa de `z`, com os limiares por zona calibrados nos
    mapas das boas de calibração `cal_z` (Fase 6b):

      pre    depois da histerese, antes da limpeza (bloco pre_ da Fase 8)
      final  pre -> morfologia (Fase 6b) -> filtro de arcos finos (Fase 6c)

    Para a ablação da Fase 10: `percentiles` troca os percentis {high, low} (zones=None: limiar
    único na ROI), use_hysteresis=False usa o limiar alto sozinho, e use_morphology /
    use_thin_arcs = False pulam a limpeza correspondente.
    """
    pl = cfg["pipeline"]
    tp, mo = percentiles or pl["threshold_percentiles"], pl["morphology"]
    q = tuple(cfg["thin_arc_filter"]["quantiles"])
    high = calibrate_threshold(cal_z, ds.roi, tp["high"], zones)[0]
    low = calibrate_threshold(cal_z, ds.roi, tp["low"], zones)[0] if use_hysteresis else high
    pre, final = {}, {}
    for s, zz in z.items():
        pre[s] = hysteresis(zz, high, low, ds.roi)
        m = clean_mask(pre[s], ds.roi, mo["open_r"], mo["close_r"], mo["min_area"]) if use_morphology else pre[s]
        final[s] = remove_thin_arcs(m, ds.target, pl["thin_arcs"]["max_thickness_px"], q)[0] if use_thin_arcs else m
    return pre, final
