"""Fase 5c — ajuste do centro por Hough, para o pipeline passar a usá-lo no lugar do Otsu.

Uso (da raiz do repositório, com o ambiente ativado; precisa de results/fase2/particao.csv):

    python scripts/ajuste_hough.py

Contexto: na Fase 5a o Hough perdeu do centroide do Otsu pelo critério combinado. Por decisão
do projeto (sugestão do professor), o pipeline passa a usar o Hough, ajustado o melhor possível.
O critério continua o mesmo: sigma mediano nos anéis (0,5 <= r < 0,95) depois de alinhar as
garrafas, com as imagens sem filtro, como na Fase 3.

Para o ajuste não se viciar no próprio conjunto:
  ajuste      só as 120 garrafas boas de referência
  conferência as 30 boas de calibração, que não entram em nenhuma escolha deste script

O diagnóstico da Fase 5a guiou a busca: o acumulador de 1 px é grosso demais (então tudo roda
na imagem original, 900 px), e um anel claro alguns pixels para dentro da silhueta compete com
ela (então a faixa de raio é estreitada, e o círculo do Hough é refinado só com as bordas a poucos
pixels dele). Grade (parâmetros na escala da imagem original):
  1. Hough puro: sigma x param1 x faixa de raio (param2 = 20)
  2. Hough + ajuste fino (`reference.refine_circle`): o melhor Hough puro e o Hough da Fase 5a,
     com três larguras de faixa
Uma exploração maior, feita antes deste script, não achou nada melhor fora desta grade.

Saídas em results/fase5c/: grade.csv (ajuste, referência) e conferencia.csv (referência e calibração)
"""

from __future__ import annotations

import itertools
import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from pdi_defeitos.config import load_config
from pdi_defeitos.io import list_samples, load_image
from pdi_defeitos.reference import center_at_size, translate
from pdi_defeitos.split import load_partition
from pdi_defeitos.stats import object_disk, radial_distance


def main() -> int:
    cfg = load_config()
    size = cfg["image"]["size"]
    out_dir = cfg["root"] / "results" / "fase5c"
    out_dir.mkdir(parents=True, exist_ok=True)
    part = load_partition(cfg["root"] / "results" / "fase2" / "particao.csv", list_samples(cfg["category_dir"]))
    part = part[part.role.isin(["reference", "calibration"])]
    gray, full = {}, {}
    for _, row in tqdm(part.iterrows(), total=len(part), desc="imagens"):
        gray[row.sample_id] = cv2.cvtColor(load_image(row.image_path, size=size), cv2.COLOR_RGB2GRAY)
        full[row.sample_id] = cv2.cvtColor(load_image(row.image_path), cv2.COLOR_RGB2GRAY)
    ref = part.loc[part.role == "reference", "sample_id"].tolist()
    cal = part.loc[part.role == "calibration", "sample_id"].tolist()
    otsu = {s: object_disk(g) for s, g in gray.items()}
    radius = float(np.mean([otsu[s][2] for s in ref]))

    def crit(centers: dict, ids: list[str]) -> float:
        t = np.mean([centers[s][:2] for s in ids], axis=0)
        st = np.stack([translate(gray[s], t[0] - centers[s][0], t[1] - centers[s][1]).astype(float) for s in ids]).std(0)
        rd = radial_distance((size, size), tuple(t), radius)
        return float(np.median(st[(rd >= 0.5) & (rd < 0.95)]))

    def run(params: dict, ids: list[str]) -> tuple[dict, int]:
        cen, fb = {}, 0
        for s in ids:
            cx, cy, r, m = center_at_size(full[s], size, params)
            cen[s] = (cx, cy, r)
            fb += m == "otsu_fallback"
        return cen, fb

    rows = []
    # 1. Hough puro
    for sigma, p1, (lo, hi) in tqdm(list(itertools.product([7, 10, 12, 15], [50, 60], [(0.97, 1.03), (0.99, 1.01), (0.998, 1.008)])),
                                   desc="Hough puro"):
        p = dict(sigma=sigma, dp=1, param1=p1, param2=20, radius_lo=lo, radius_hi=hi)
        cen, fb = run(p, ref)
        rows.append({"etapa": "hough", **p, "refine_band": 0, "plano_b": fb, "sigma_aneis_ref": crit(cen, ref)})
    grid = pd.DataFrame(rows)
    valid = grid[grid.plano_b == 0]
    best = valid.loc[valid.sigma_aneis_ref.idxmin()]
    base_best = {k: best[k] for k in ("sigma", "dp", "param1", "param2", "radius_lo", "radius_hi")}
    base_5a = dict(sigma=2 * full[ref[0]].shape[0] / size, dp=1, param1=60, param2=30, radius_lo=0.97, radius_hi=1.03)
    # 2. Hough + ajuste fino
    for name, base in (("melhor Hough puro", base_best), ("Hough da Fase 5a", base_5a)):
        for band in (5, 8, 12):
            p = {**base, "refine_band": band, "canny": (30, 50), "refine_iters": 3}
            cen, fb = run(p, ref)
            rows.append({"etapa": f"hough + ajuste ({name})", **{k: p[k] for k in base}, "refine_band": band,
                         "plano_b": fb, "sigma_aneis_ref": crit(cen, ref)})
    grid = pd.DataFrame(rows)
    grid.to_csv(out_dir / "grade.csv", index=False, float_format="%.4f", lineterminator="\n")

    # 3. Escolha (só referência) e conferência na calibração
    valid = grid[grid.plano_b == 0]
    win = valid.loc[valid.sigma_aneis_ref.idxmin()]
    chosen = {k: win[k] for k in ("sigma", "dp", "param1", "param2", "radius_lo", "radius_hi")}
    if win.refine_band > 0:
        chosen.update(refine_band=win.refine_band, canny=(30, 50), refine_iters=3)
    cands = {"otsu": None, "hough puro (melhor)": base_best, "escolhido": chosen,
             "Hough da Fase 5a + ajuste": {**base_5a, "refine_band": win.refine_band or 8, "canny": (30, 50), "refine_iters": 3}}
    conf = []
    for name, p in cands.items():
        cen = otsu if p is None else run(p, ref + cal)[0]
        conf.append({"metodo": name, "sigma_aneis_ref": crit(cen, ref), "sigma_aneis_cal": crit(cen, cal)})
    conf = pd.DataFrame(conf)
    conf.to_csv(out_dir / "conferencia.csv", index=False, float_format="%.4f", lineterminator="\n")

    pd.set_option("display.width", 200)
    print("\n1) Grade nas 120 de referência (as 8 melhores sem plano B)")
    print(valid.sort_values("sigma_aneis_ref").head(8).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n2) Escolhido (pela referência):", {k: (round(float(v), 3) if not isinstance(v, tuple) else v) for k, v in chosen.items()})
    print("\n3) Conferência: calibração fora do ajuste")
    print(conf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaídas em {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
