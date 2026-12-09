"""Fase 8 — atributos: cada imagem vira uma linha de números com significado físico.

Uso (da raiz do repositório, com o ambiente do lock ativado; precisa de results/fase2/particao.csv,
results/fase5a/zonas.csv e results/fase6c/metricas_por_imagem.csv):

    python scripts/run_fase8.py

A fase só MEDE: não há grade nem regra de decisão (quem compara grupos e classificadores é a
Fase 9). Os parâmetros e o motivo de cada grupo estão no config.yaml, seção `features`.

Para cada imagem de avaliação (133), desenvolvimento (9) e calibração (30, conferência das boas):
  1. mapa z e máscaras do pipeline atual (pipeline.anomaly_maps e pipeline.final_masks): `pre`
     (depois da histerese) e `final` (Fase 6c). O script confere que a máscara final reproduz
     pixel a pixel a da Fase 6c (results/fase6c/metricas_por_imagem.csv);
  2. atributos (features.image_features): pre_ na máscara pre; geo_, int_, tex_ e cnt_ no maior
     componente da máscara final (ou, se ela sai vazia, num disco em volta do pixel de maior z).

Cor: o RGB passa pelo mesmo Gaussiano e pelo mesmo deslocamento do cinza e vai para o Lab (como no
Método B da Fase 5); a e b entram relativos à média das 120 de referência.

Saídas em results/fase8/: atributos.csv (uma linha por imagem), resumo_por_classe.csv,
conferencia_desenvolvimento.png
"""

from __future__ import annotations

import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from pdi_defeitos import features as F
from pdi_defeitos import metrics, viz
from pdi_defeitos.config import load_config
from pdi_defeitos.io import load_sample
from pdi_defeitos.pipeline import anomaly_maps, final_masks, load_dataset
from pdi_defeitos.reference import translate, zone_map

ROLES = ["evaluation", "development", "calibration"]


def lab_ab(ds, row, size: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Canais a e b do Lab, com o mesmo Gaussiano e o mesmo deslocamento do cinza."""
    rgb, _ = load_sample(row, size=size)
    rgb = cv2.GaussianBlur(rgb, (0, 0), sigma)
    dx, dy = ds.shift[row.sample_id]
    lab = cv2.cvtColor(translate(rgb, dx, dy).astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    return lab[..., 1].astype(np.float64), lab[..., 2].astype(np.float64)


def main() -> int:
    cfg = load_config()
    fc, pl = cfg["features"], cfg["pipeline"]
    q = tuple(cfg["thin_arc_filter"]["quantiles"])
    out_dir = cfg["root"] / "results" / "fase8"
    out_dir.mkdir(parents=True, exist_ok=True)
    if fc["texture_image"] != "sem_filtro":
        raise ValueError("features.texture_image: só 'sem_filtro' está implementado")

    ds = load_dataset(cfg)
    zt = pd.read_csv(cfg["root"] / "results" / "fase5a" / "zonas.csv")
    zones = zone_map(ds.roi.shape, ds.target, zt.r_fim_px.iloc[:-1].tolist())
    rows = ds.part[ds.part.role.isin(ROLES)]
    ids = rows.sample_id.tolist()
    cal = ds.ids("calibration")

    am = anomaly_maps(ds, cfg, ids)
    pre, final = final_masks(ds, cfg, am.z, [am.z[s] for s in cal], zones)

    # Conferência: a máscara final é a da Fase 6c, pixel a pixel (tp, fp, fn de cada imagem)
    ref6c = pd.read_csv(cfg["root"] / "results" / "fase6c" / "metricas_por_imagem.csv")
    ref6c = ref6c[ref6c.variante == "Fase 6c"].set_index("sample_id")
    diverge = [s for s in ref6c.index
               if tuple(metrics.image_metrics(final[s], ds.aligned_gt(s), ds.roi)[k] for k in ("tp", "fp", "fn"))
               != tuple(int(ref6c.loc[s, k]) for k in ("tp", "fp", "fn"))]
    if diverge:
        raise RuntimeError(f"máscara final diferente da Fase 6c em {len(diverge)} imagens: {diverge[:5]}")

    # Cor: média de a e b nas 120 de referência
    size, sigma = cfg["image"]["size"], pl["denoise"]["sigma"]
    by_id = ds.part.set_index("sample_id", drop=False)
    ref_ab = [lab_ab(ds, by_id.loc[s], size, sigma) for s in tqdm(ds.ids("reference"), desc="Lab referência")]
    mu_a = np.mean([a for a, _ in ref_ab], axis=0)
    mu_b = np.mean([b for _, b in ref_ab], axis=0)

    table = []
    for row in tqdm(rows.itertuples(), total=len(rows), desc="atributos"):
        s = row.sample_id
        a, b = lab_ab(ds, by_id.loc[s], size, sigma)
        raw = np.clip(np.round(ds.aligned(ds.gray[s], s)), 0, 255).astype(np.uint8)
        feats = F.image_features(
            final[s], pre[s], am.z[s], diff=am.images[s] - am.model.mean, da=a - mu_a, db=b - mu_b, raw=raw,
            grad_diff=am.grads[s] - am.gmodel.mean, roi=ds.roi, zones=zones, center=ds.target,
            radius=ds.radius, q=q, fc=fc)
        table.append({"sample_id": s, "label": row.label, "defect_type": row.defect_type, "split": row.split,
                      "role": row.role, **feats})
    table = pd.DataFrame(table)
    table.to_csv(out_dir / "atributos.csv", index=False, float_format="%.5f", lineterminator="\n")

    # --- Conferência e resumo -------------------------------------------------------------------
    cols = [c for c in table.columns if c.split("_")[0] in {"pre", "geo", "int", "tex", "cnt"}]
    n_ev = (table.role == "evaluation").sum()
    missing = int(table[cols].isna().sum().sum() + (~np.isfinite(table[cols].to_numpy())).sum())
    table["grupo"] = np.where(table.defect_type == "good", "good_" + table.split, table.defect_type)
    summary = table.groupby(["role", "grupo"])[cols].median().T
    summary.to_csv(out_dir / "resumo_por_classe.csv", float_format="%.4f", lineterminator="\n")
    n_by_group = {g: len(cols_) for g, cols_ in pd.Series(cols).groupby(pd.Series(cols).str.split("_").str[0])}

    dev = ds.ids("development")
    fig = viz.panel_grid([[am.images[s], am.z[s], pre[s], final[s]] for s in dev],
                         [s.split("/", 1)[1] for s in dev],
                         ["imagem alinhada", "mapa z", "pre (histerese)", "final (6c)"],
                         cmaps=["gray", "magma", "gray", "gray"], vmax=[255, 15, 1, 1])
    fig.savefig(out_dir / "conferencia_desenvolvimento.png", dpi=90)

    pd.set_option("display.width", 240)
    print(f"Máscara final idêntica à da Fase 6c nas {len(ref6c)} imagens de desenvolvimento e avaliação.")
    print(f"Linhas: {len(table)} ({n_ev} de avaliação); colunas de atributos: {len(cols)} {n_by_group}; "
          f"valores ausentes ou infinitos: {missing}")
    show = ["pre_z_max", "pre_area_topz", "pre_esp_topz", "geo_mascara_vazia", "geo_area", "geo_r_int",
            "geo_ext_angular", "geo_solidez", "geo_ori_radial", "int_dI_media", "int_frac_claros",
            "tex_lbp_entropia"]
    print("\nMedianas por grupo (desenvolvimento e calibração; a avaliação está no resumo_por_classe.csv)")
    print(summary.loc[show, [c for c in summary.columns if c[0] != "evaluation"]]
          .to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\nSaídas em {out_dir}")
    return 0 if (missing == 0 and n_ev == 133) else 1


if __name__ == "__main__":
    sys.exit(main())
