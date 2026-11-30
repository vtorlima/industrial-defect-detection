"""Fase 5b — versão simplificada do Método A, sugerida pelo professor.

Uso (da raiz do repositório, com o ambiente ativado; precisa de results/fase2/particao.csv
e results/fase5a/zonas.csv):

    python scripts/run_fase5b.py

Pergunta: precisa do desvio por pixel? A sugestão do professor é subtrair a imagem da
garrafa média das boas, D = |I - mu|, e julgar D pela variação normal de cada zona (a média
e o desvio de D nas boas, zona a zona), sem dividir pixel a pixel pelo desvio, como faz
o mapa z = |I - mu| / (sigma + eps) desde a Fase 3.

Uma mudança por vez, no mapa de intensidade, tudo o mais igual à Fase 5 (Gaussiano sigma = 2,
alinhamento pelo Otsu, mu das 120 de referência, zonas da Fase 5a, calibração nas 30 boas):
  A1    z, limiar por zona (percentil 99,5)                  Fase 5 sem histerese
  A1+h  z, limiar por zona + histerese (percentil 98)        Fase 5, escolha final
  S1    D, limiar por zona (percentil 99,5)                  a mesma regra, sem o desvio por pixel
  S1+h  D, limiar por zona + histerese (percentil 98)        idem, com a histerese da Fase 5
  S2    D, limiar = média + k desvios de D na zona           "média e desvio padrão por faixa"
  S3    D, Otsu por zona em cada imagem                      "threshold Otsu por faixa"

Regra de decisão (config.yaml, seção `simplified`, fixada antes de rodar): S1+h substitui
A1+h se o Dice no desenvolvimento cair menos que `decision_tie`; no empate vence o mais
simples. S2 e S3 são registrados para o relatório. A avaliação é medida no fim, só registro.

Saídas em results/fase5b/: variantes_desenvolvimento.csv, zonas.csv, resumo.csv,
metricas_por_imagem.csv, exemplos_desenvolvimento.png
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from pdi_defeitos import metrics, viz
from pdi_defeitos.config import load_config
from pdi_defeitos.pipeline import evaluate_map, evaluate_masks, load_dataset
from pdi_defeitos.preprocess import denoise
from pdi_defeitos.reference import ReferenceModel, zone_map
from pdi_defeitos.segment import calibrate_threshold, hysteresis, otsu_by_zone, zone_mean_std_threshold

METRICS = ["dice", "iou", "precision", "recall", "n_pred_components", "cal_components", "cal_fp_frac"]


def main() -> int:
    cfg = load_config()
    rc, tie = cfg["reference"], cfg["decision_tie"]
    q, q_low, k = rc["threshold_percentile"], cfg["pipeline"]["hysteresis_low_percentile"], cfg["simplified"]["sigma_k"]
    out_dir = cfg["root"] / "results" / "fase5b"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(cfg)
    roi = ds.roi > 0
    ref_ids, cal_ids, dev_ids, eval_ids = (ds.ids(r) for r in ("reference", "calibration", "development", "evaluation"))
    used = cal_ids + dev_ids + eval_ids
    zt = pd.read_csv(cfg["root"] / "results" / "fase5a" / "zonas.csv")
    zones = zone_map(ds.roi.shape, ds.target, zt.r_fim_px.iloc[:-1].tolist())

    imgs = {s: ds.aligned(denoise(ds.gray[s], **cfg["pipeline"]["denoise"]), s) for s in ref_ids + used}
    model = ReferenceModel.fit(np.stack([imgs[s] for s in ref_ids]), ds.target, ds.radius, rc["roi_frac"], rc["eps"])
    maps = {"z": {s: model.anomaly_map(imgs[s]) for s in used},
            "D": {s: np.abs(imgs[s] - model.mean) * ds.roi for s in used}}

    def cal(m):
        return [maps[m][s] for s in cal_ids]

    def build(m, rule):
        """Máscaras de uma variante para calibração, desenvolvimento e avaliação."""
        if rule == "otsu":
            return {s: otsu_by_zone(maps[m][s], ds.roi, zones) for s in used}
        if rule == "media+k":
            thr = zone_mean_std_threshold(cal(m), ds.roi, zones, k)[0]
            return {s: (maps[m][s] >= thr) & roi for s in used}
        high = calibrate_threshold(cal(m), ds.roi, q, zones)[0]
        low = calibrate_threshold(cal(m), ds.roi, q_low, zones)[0] if rule == "percentil+h" else high
        return {s: hysteresis(maps[m][s], high, low, ds.roi) for s in used}

    variants = {"A1": ("z", "percentil"), "A1+h": ("z", "percentil+h"), "S1": ("D", "percentil"),
                "S1+h": ("D", "percentil+h"), "S2": ("D", "media+k"), "S3": ("D", "otsu")}
    masks, rows = {}, []
    auroc = {m: evaluate_map(ds, maps[m], q, zones=zones)["auroc"] for m in maps}
    for v, (m, rule) in variants.items():
        masks[v] = build(m, rule)
        r = evaluate_masks(ds, {s: masks[v][s] for s in cal_ids + dev_ids})
        rows.append({"variante": v, "mapa": m, "limiar": rule, "auroc_mapa": auroc[m],
                     **{c: r[c] for c in METRICS + [c for c in r if c.startswith("dice_")]}})
    var = pd.DataFrame(rows)
    d_a, d_s = var.set_index("variante").dice["A1+h"], var.set_index("variante").dice["S1+h"]
    adopt = bool(d_s > d_a - tie)
    var["decisao"] = ""
    var.loc[var.variante == "S1+h", "decisao"] = "adotada" if adopt else "reprovada"
    var.to_csv(out_dir / "variantes_desenvolvimento.csv", index=False, float_format="%.4f", lineterminator="\n")

    # Estatísticas por zona nas boas de calibração: o "normal" de cada zona, nos dois mapas
    zrows = []
    for m in maps:
        _, vals, means, stds = zone_mean_std_threshold(cal(m), ds.roi, zones, k)
        pct = calibrate_threshold(cal(m), ds.roi, q, zones)[1]
        for i, name in enumerate(zt.zona):
            sel = roi & (zones == i)
            zrows.append({"mapa": m, "zona": name, "media": means[i], "desvio": stds[i], f"media+{k:g}desvios": vals[i],
                          f"percentil_{q}": pct[i], "sigma_por_pixel_mediano": float(np.median(model.std[sel])),
                          "sigma_por_pixel_p95": float(np.percentile(model.std[sel], 95))})
    ztab = pd.DataFrame(zrows)
    ztab.to_csv(out_dir / "zonas.csv", index=False, float_format="%.4f", lineterminator="\n")

    # Avaliação (registro): todas as variantes, mesmas escolhas
    per = []
    for v in variants:
        for row in ds.part[ds.part.role.isin(["development", "evaluation"])].itertuples():
            per.append({"variante": v, "sample_id": row.sample_id, "role": row.role, "split": row.split,
                        "defect_type": row.defect_type,
                        **metrics.image_metrics(masks[v][row.sample_id].astype(np.uint8), ds.aligned_gt(row.sample_id), ds.roi)})
    per = pd.DataFrame(per)
    per.to_csv(out_dir / "metricas_por_imagem.csv", index=False, float_format="%.5f", lineterminator="\n")
    per["grupo"] = np.where(per.defect_type == "good", "good_" + per.split, per.defect_type)
    summ = []
    for (v, role), g in per.groupby(["variante", "role"]):
        for frame in (g, g[g.defect_type != "good"].assign(grupo="defeituosas")):
            s = metrics.summarize(frame, by="grupo").reset_index()
            s.insert(0, "role", role)
            s.insert(0, "variante", v)
            summ.append(s)
    summary = pd.concat(summ, ignore_index=True)
    summary.to_csv(out_dir / "resumo.csv", index=False, float_format="%.4f", lineterminator="\n")

    fig = viz.panel_grid(
        [[imgs[s], ds.aligned_gt(s), masks["A1+h"][s], masks["S1+h"][s], masks["S2"][s], masks["S3"][s]] for s in dev_ids],
        [s.split("/", 1)[1] for s in dev_ids],
        ["imagem alinhada", "GT", "A1+h · z (Fase 5)", "S1+h · D", f"S2 · D, média + {k:g} desvios", "S3 · D, Otsu por zona"],
        cmaps=["gray"] * 6, vmax=[255, 1, 1, 1, 1, 1],
    )
    fig.savefig(out_dir / "exemplos_desenvolvimento.png", dpi=100)

    pd.set_option("display.width", 220)
    f = lambda v: f"{v:.3f}"
    print("\n1) DESENVOLVIMENTO (decisão)")
    print(var.drop(columns=["n_pred_components"]).to_string(index=False, float_format=f))
    print(f"   S1+h × A1+h: Dice {d_s:.3f} × {d_a:.3f} -> {'ADOTADA' if adopt else 'reprovada'} (empate se diferença < {tie})")
    print("\n2) O normal de cada zona nas 30 boas de calibração")
    print(ztab.to_string(index=False, float_format=f))
    c2 = ["variante", "grupo", "n", "dice_mean", "precision_mean", "recall_mean", "dice_agg", "fp_frac_mean", "empty_pred"]
    print("\n3) AVALIAÇÃO (registro)")
    print(summary.loc[summary.role == "evaluation", c2].to_string(index=False, float_format=f))
    print(f"\nSaídas em {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
