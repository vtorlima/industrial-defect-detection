"""Fase 5a — centro da garrafa por Hough × centroide do Otsu (orientação do professor).

Uso (da raiz do repositório, com o ambiente ativado; precisa de results/fase2/particao.csv):

    python scripts/run_fase5a.py

Pergunta: o círculo da silhueta (Hough) alinha as garrafas melhor que o centroide do
Otsu, usado desde a Fase 3? O Hough não se desloca com uma mancha, mas o seu acumulador
tem resolução de 1 px, e a garrafa se move menos que isso (desvio de 0,6 px na Fase 1).

Métodos comparados (uma mudança por vez: só a forma de achar o centro):
  otsu            centroide do objeto separado por Otsu (Fase 3)
  hough           find_center na imagem de 256 px, depois do Gaussiano do pipeline
  hough_original  find_center na imagem original (900 px), Gaussiano na mesma escala;
                  o acumulador fica 3,5x mais fino. Separa "o Hough é pior" de
                  "a grade do acumulador é grossa demais"

Critério (fixado antes de rodar, no config.yaml, seção `center`): o mesmo da Fase 3,
sigma mediano nos anéis (0,5 <= r < 0,95) depois de alinhar as 120 de referência, com
as imagens sem filtro, como lá. O Hough é adotado se ficar igual ou abaixo do Otsu;
diferença relativa menor que `tie_rel` é empate, e no empate a troca vale como ganho
de robustez. O plano B não pode passar de `max_fallback_frac` das imagens.

Robustez, por imagem: mediana de |I - mu| nos anéis, cada método com a sua própria mu.
Só imagens fora da avaliação entram na contagem; a avaliação é registrada, não usada.

Saídas em results/fase5a/: centro.csv, centros_por_imagem.csv
"""

from __future__ import annotations

import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from pdi_defeitos.config import load_config
from pdi_defeitos.io import list_samples, load_image
from pdi_defeitos.reference import find_center, translate
from pdi_defeitos.split import load_partition
from pdi_defeitos.stats import object_disk, radial_distance

REGIONS = {"fundo (r<0,5)": (0, 0.5), "anéis (0,5<=r<0,95)": (0.5, 0.95)}  # as da Fase 3
RINGS = "anéis (0,5<=r<0,95)"


def main() -> int:
    cfg = load_config()
    size, cc = cfg["image"]["size"], cfg["center"]
    sigma = cfg["pipeline"]["denoise"]["sigma"]  # Gaussiano escolhido na Fase 4
    out_dir = cfg["root"] / "results" / "fase5a"
    out_dir.mkdir(parents=True, exist_ok=True)

    part = load_partition(cfg["root"] / "results" / "fase2" / "particao.csv", list_samples(cfg["category_dir"]))
    ref_ids = part.loc[part.role == "reference", "sample_id"].tolist()

    # 1. Centro de cada garrafa pelos três métodos
    gray, centers, used = {}, {m: {} for m in ("otsu", "hough", "hough_original")}, {}
    for _, row in tqdm(part.iterrows(), total=len(part), desc="centros"):
        # 256 px exatamente como nas Fases 3 e 4 (reduz em RGB, depois converte)
        g = cv2.cvtColor(load_image(row.image_path, size=size), cv2.COLOR_RGB2GRAY)
        full = cv2.cvtColor(load_image(row.image_path), cv2.COLOR_RGB2GRAY)
        sid, k = row.sample_id, full.shape[0] / size
        gray[sid] = g
        centers["otsu"][sid] = object_disk(g)
        *c, used[("hough", sid)] = find_center(g, sigma=sigma, **cc["hough"])
        centers["hough"][sid] = tuple(c)
        cx, cy, r, used[("hough_original", sid)] = find_center(full, sigma=sigma * k, **cc["hough"])
        # Centro de pixel em 900 px -> 256 px (mesma convenção do cv2.resize)
        centers["hough_original"][sid] = ((cx + 0.5) / k - 0.5, (cy + 0.5) / k - 0.5, r / k)

    # Regiões com o mesmo raio para todos os métodos (o do Otsu, como na Fase 3)
    radius = float(np.mean([centers["otsu"][i][2] for i in ref_ids]))
    mask_eval = part.role != "evaluation"

    rows, residual = [], {}
    for method, cen in centers.items():
        target = tuple(np.mean([cen[i][:2] for i in ref_ids], axis=0))
        aligned = {s: translate(g, target[0] - cen[s][0], target[1] - cen[s][1]).astype(np.float64) for s, g in gray.items()}
        stack = np.stack([aligned[i] for i in ref_ids])
        mu, std = stack.mean(0), stack.std(0)
        rdist = radial_distance((size, size), target, radius)
        rings = (rdist >= 0.5) & (rdist < 0.95)
        residual[method] = {s: float(np.median(np.abs(a - mu)[rings])) for s, a in aligned.items()}
        n_fb = sum(used.get((method, s)) == "otsu_fallback" for s in gray)
        for name, (lo, hi) in REGIONS.items():
            sel = (rdist >= lo) & (rdist < hi)
            rows.append({"metodo": method, "regiao": name, "std_mediano": np.median(std[sel]),
                         "std_p95": np.percentile(std[sel], 95), "plano_b": n_fb, "plano_b_frac": n_fb / len(gray)})
    tab = pd.DataFrame(rows)

    # 2. Critério
    ring_std = tab[tab.regiao == RINGS].set_index("metodo").std_mediano
    tab["dif_rel_otsu"] = tab.apply(lambda r: r.std_mediano / tab[(tab.metodo == "otsu") & (tab.regiao == r.regiao)].std_mediano.iloc[0] - 1, axis=1)
    adopt = {m: bool(ring_std[m] <= ring_std["otsu"] * (1 + cc["tie_rel"])
                     and tab[tab.metodo == m].plano_b_frac.iloc[0] <= cc["max_fallback_frac"])
             for m in ("hough", "hough_original")}
    tab["aprovado"] = tab.metodo.map(adopt)
    tab.to_csv(out_dir / "centro.csv", index=False, float_format="%.4f", lineterminator="\n")

    # 3. Por imagem: centros, distância ao Otsu, plano B e resíduo nos anéis
    per = part[["sample_id", "role", "defect_type"]].copy()
    for m, cen in centers.items():
        per[f"{m}_x"] = per.sample_id.map(lambda s: cen[s][0])
        per[f"{m}_y"] = per.sample_id.map(lambda s: cen[s][1])
        per[f"{m}_residuo"] = per.sample_id.map(residual[m])
    for m in ("hough", "hough_original"):
        per[f"{m}_metodo"] = per.sample_id.map(lambda s: used[(m, s)])
        per[f"{m}_dist_otsu"] = np.hypot(per[f"{m}_x"] - per.otsu_x, per[f"{m}_y"] - per.otsu_y)
    per.to_csv(out_dir / "centros_por_imagem.csv", index=False, float_format="%.4f", lineterminator="\n")

    # Resumo no terminal
    pd.set_option("display.width", 160)
    print("\n1) Sigma por pixel entre as 120 de referência, alinhadas por cada método")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n   Critério: anéis <= Otsu x (1 + {cc['tie_rel']}) = {ring_std['otsu'] * (1 + cc['tie_rel']):.3f}; "
          f"plano B <= {cc['max_fallback_frac']:.0%}")
    for m, ok in adopt.items():
        print(f"   {m}: {'APROVADO' if ok else 'reprovado'} (anéis {ring_std[m]:.3f} × Otsu {ring_std['otsu']:.3f})")
    fit = per[mask_eval.values]
    print(f"\n2) Robustez por imagem (fora da avaliação, {len(fit)} imagens): resíduo nos anéis menor que o do Otsu em")
    for m in ("hough", "hough_original"):
        better = (fit[f"{m}_residuo"] < fit.otsu_residuo).sum()
        print(f"   {m}: {better} imagens ({better / len(fit):.0%}); distância ao centro do Otsu: "
              f"mediana {fit[f'{m}_dist_otsu'].median():.2f} px, máxima {fit[f'{m}_dist_otsu'].max():.2f} px")
    ex = per[per.sample_id == "test/contamination/013"]
    if len(ex):
        e = ex.iloc[0]
        print("\n3) Exemplo citado pelo professor (avaliação; só registro): test/contamination/013")
        for m in ("hough", "hough_original"):
            print(f"   {m}: {e[f'{m}_dist_otsu']:.2f} px do Otsu; resíduo {e[f'{m}_residuo']:.2f} × Otsu {e.otsu_residuo:.2f}")
    print(f"\nSaídas em {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
