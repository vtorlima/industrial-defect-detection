"""Fase 6 — morfologia (Experimento 2): o efeito da abertura, do fechamento e da remoção de
componentes pequenos sobre os falsos positivos.

Uso (da raiz do repositório, com o ambiente ativado; precisa de results/fase2/particao.csv
e results/fase5a/zonas.csv):

    python scripts/run_fase6.py

Ponto de partida: o Método A da Fase 5 (mapa z, limiar por zona no percentil 99,5 e histerese
com limiar baixo no percentil 98 das boas de calibração), nos dois mapas que seguem da Fase 4
(intensidade e máximo com o Sobel). O professor confirmou que a histerese fica. Ela triplica os
pixels marcados nas garrafas boas (0,5% -> ~1,5%); a morfologia precisa trazer isso de volta.

Operações (Guia Morfologia), nesta ordem, com disco como elemento estruturante:
  abertura   raio 0 a 3: apaga arcos finos ao longo dos anéis e pontos de reflexo
  fechamento raio 0 a 3: une fragmentos da mesma quebra
  remoção    área mínima 0, 100, 200 ou 377 px: nunca acima do menor defeito do dataset (378 px)

Regra de decisão (config.yaml, seção `morphology`, fixada antes de rodar): entre as combinações
com no máximo 0,5% de pixels marcados nas 30 boas de calibração, vence a de maior Dice nas 9 de
desenvolvimento; empate (< decision_tie) -> a mais simples. Se nenhuma respeitar a restrição, entre
as que ficam a até decision_tie do maior Dice, a de menos pixels marcados. A avaliação é medida no
fim, com a escolha feita, só como registro.

Saídas em results/fase6/: grade_desenvolvimento.csv, efeito_por_operacao.csv, areas_espurias.csv,
metricas_por_imagem.csv, resumo.csv, precisao_recall.png, exemplos_desenvolvimento.png
"""

from __future__ import annotations

import itertools
import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from pdi_defeitos import metrics, viz
from pdi_defeitos.config import load_config
from pdi_defeitos.pipeline import evaluate_masks, load_dataset
from pdi_defeitos.preprocess import denoise, sobel_magnitude
from pdi_defeitos.reference import ReferenceModel, zone_map
from pdi_defeitos.segment import calibrate_threshold, clean_mask, hysteresis

METRICS = ["dice", "iou", "precision", "recall", "n_pred_components", "cal_components", "cal_fp_frac"]
MAP_ORDER = {"intensidade": 0, "maximo": 1}


def main() -> int:
    cfg = load_config()
    rc, ec, mc, tie = cfg["reference"], cfg["edges"], cfg["morphology"], cfg["decision_tie"]
    q, q_low = rc["threshold_percentile"], cfg["pipeline"]["hysteresis_low_percentile"]
    out_dir = cfg["root"] / "results" / "fase6"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(cfg)
    ref_ids, cal_ids, dev_ids, eval_ids = (ds.ids(r) for r in ("reference", "calibration", "development", "evaluation"))
    used = cal_ids + dev_ids + eval_ids
    zt = pd.read_csv(cfg["root"] / "results" / "fase5a" / "zonas.csv")
    zones = zone_map(ds.roi.shape, ds.target, zt.r_fim_px.iloc[:-1].tolist())

    # Mapas da Fase 4 e máscaras da Fase 5 (limiar por zona + histerese)
    imgs = {s: ds.aligned(denoise(ds.gray[s], **cfg["pipeline"]["denoise"]), s) for s in ref_ids + used}
    model = ReferenceModel.fit(np.stack([imgs[s] for s in ref_ids]), ds.target, ds.radius, rc["roi_frac"], rc["eps"])
    grads = {s: sobel_magnitude(im) for s, im in imgs.items()}
    gmodel = ReferenceModel.fit(np.stack([grads[s] for s in ref_ids]), ds.target, ds.radius, rc["roi_frac"], ec["grad_eps"])
    z_int = {s: model.anomaly_map(imgs[s]) for s in used}
    maps = {"intensidade": z_int, "maximo": {s: np.maximum(z_int[s], gmodel.anomaly_map(grads[s])) for s in used}}
    base, simple = {}, {}
    for m in cfg["pipeline"]["anomaly_maps_fase5"]:
        cal_maps = [maps[m][s] for s in cal_ids]
        high = calibrate_threshold(cal_maps, ds.roi, q, zones)[0]
        low = calibrate_threshold(cal_maps, ds.roi, q_low, zones)[0]
        base[m] = {s: hysteresis(maps[m][s], high, low, ds.roi) for s in used}
        simple[m] = {s: hysteresis(maps[m][s], high, high, ds.roi) for s in cal_ids + dev_ids}  # sem histerese, referência

    # Áreas dos componentes espúrios nas boas de calibração (o que a remoção precisa apagar)
    areas = []
    for m, masks in base.items():
        for s in cal_ids:
            _, _, st, _ = cv2.connectedComponentsWithStats(masks[s], connectivity=8)
            areas += [{"mapa": m, "area": int(a)} for a in st[1:, cv2.CC_STAT_AREA]]
    areas = pd.DataFrame(areas)
    area_tab = areas.groupby("mapa").area.describe(percentiles=[0.5, 0.75, 0.9, 0.95]).reset_index()
    area_tab["frac_abaixo_378"] = areas.groupby("mapa").area.apply(lambda a: (a < 378).mean()).values
    area_tab.to_csv(out_dir / "areas_espurias.csv", index=False, float_format="%.2f", lineterminator="\n")

    # Grade de combinações, só calibração e desenvolvimento
    rows = []
    combos = list(itertools.product(base, mc["open_r"], mc["close_r"], mc["min_area"]))
    for m, o, c, a in tqdm(combos, desc="morfologia"):
        masks = {s: clean_mask(base[m][s], ds.roi, o, c, a) for s in cal_ids + dev_ids}
        r = evaluate_masks(ds, masks)
        rows.append({"mapa": m, "abertura_r": o, "fechamento_r": c, "area_min": a,
                     **{k: r[k] for k in METRICS + [k for k in r if k.startswith("dice_")]}})
    for m in base:
        r = evaluate_masks(ds, simple[m])
        rows.append({"mapa": m, "abertura_r": -1, "fechamento_r": -1, "area_min": -1,
                     **{k: r[k] for k in METRICS + [k for k in r if k.startswith("dice_")]}})
    grid = pd.DataFrame(rows)
    grid["n_ops"] = (grid.abertura_r > 0).astype(int) + (grid.fechamento_r > 0) + (grid.area_min > 0)
    grid["simplicidade"] = list(zip(grid.mapa.map(MAP_ORDER), grid.n_ops, grid.abertura_r + grid.fechamento_r, grid.area_min))
    cand = grid[grid.abertura_r >= 0]  # a linha "sem histerese" é só referência

    # Regra de decisão
    ok = cand[cand.cal_fp_frac <= mc["max_cal_fp_frac"]]
    if len(ok):
        top = ok.dice.max()
        pool = ok[ok.dice >= top - tie]
        win = pool.sort_values("simplicidade").index[0]
        rule = f"{len(ok)} combinações respeitam a restrição; vence a mais simples a até {tie} do maior Dice ({top:.3f})"
    else:
        top = cand.dice.max()
        pool = cand[cand.dice >= top - tie]
        win = pool.sort_values(["cal_fp_frac", "simplicidade"]).index[0]
        rule = "nenhuma combinação respeita a restrição; vence a de menos pixels marcados perto do maior Dice"
    grid["escolhida"] = grid.index == win
    grid.drop(columns=["simplicidade"]).to_csv(out_dir / "grade_desenvolvimento.csv", index=False, float_format="%.4f",
                                                lineterminator="\n")
    ch = grid.loc[win]

    # Efeito de cada operação sozinha, a partir das máscaras com histerese (Experimento 2)
    def one(m, o, c, a):
        return grid[(grid.mapa == m) & (grid.abertura_r == o) & (grid.fechamento_r == c) & (grid.area_min == a)].iloc[0]
    eff = []
    for m in base:
        eff.append({"mapa": m, "operacao": "sem histerese (referência)", **one(m, -1, -1, -1)[METRICS].to_dict()})
        eff.append({"mapa": m, "operacao": "histerese, sem limpeza", **one(m, 0, 0, 0)[METRICS].to_dict()})
        for r_ in mc["open_r"][1:]:
            eff.append({"mapa": m, "operacao": f"só abertura r={r_}", **one(m, r_, 0, 0)[METRICS].to_dict()})
        for r_ in mc["close_r"][1:]:
            eff.append({"mapa": m, "operacao": f"só fechamento r={r_}", **one(m, 0, r_, 0)[METRICS].to_dict()})
        for a_ in mc["min_area"][1:]:
            eff.append({"mapa": m, "operacao": f"só remoção < {a_} px", **one(m, 0, 0, a_)[METRICS].to_dict()})
    eff = pd.DataFrame(eff)
    eff.to_csv(out_dir / "efeito_por_operacao.csv", index=False, float_format="%.4f", lineterminator="\n")

    # Escolha aplicada a desenvolvimento e avaliação (registro), antes e depois da limpeza
    final = {"antes (histerese)": {s: base[ch.mapa][s] for s in dev_ids + eval_ids},
             "depois (morfologia)": {s: clean_mask(base[ch.mapa][s], ds.roi, int(ch.abertura_r), int(ch.fechamento_r),
                                                   int(ch.area_min)) for s in dev_ids + eval_ids}}
    per = []
    for v, masks in final.items():
        for row in ds.part[ds.part.role.isin(["development", "evaluation"])].itertuples():
            per.append({"variante": v, "mapa": ch.mapa, "sample_id": row.sample_id, "role": row.role, "split": row.split,
                        "defect_type": row.defect_type,
                        **metrics.image_metrics(masks[row.sample_id], ds.aligned_gt(row.sample_id), ds.roi)})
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

    # Figuras
    label = f"{ch.mapa}: abertura r={int(ch.abertura_r)}, fechamento r={int(ch.fechamento_r)}, remoção < {int(ch.area_min)} px"
    fig = viz.pr_scatter(cand.assign(grupo=cand.mapa), "grupo", win,
                         {m: tuple(one(m, 0, 0, 0)[["precision", "recall"]]) for m in base},
                         "Precisão × recall de cada combinação de morfologia",
                         f"Desenvolvimento. Escolhida: {label}")
    fig.savefig(out_dir / "precisao_recall.png", dpi=110)
    fig = viz.panel_grid(
        [[imgs[s], ds.aligned_gt(s), final["antes (histerese)"][s], final["depois (morfologia)"][s]] for s in dev_ids],
        [s.split("/", 1)[1] for s in dev_ids],
        ["imagem alinhada", "GT", "antes: histerese", "depois: morfologia"],
        cmaps=["gray"] * 4, vmax=[255, 1, 1, 1],
    )
    fig.savefig(out_dir / "exemplos_desenvolvimento.png", dpi=100)

    pd.set_option("display.width", 220)
    f = lambda v: f"{v:.3f}"
    print("\n1) Áreas dos componentes espúrios nas boas de calibração (antes da limpeza)")
    print(area_tab.to_string(index=False, float_format=f))
    print("\n2) Efeito de cada operação sozinha (desenvolvimento; boas de calibração)")
    print(eff.to_string(index=False, float_format=f))
    print(f"\n3) Decisão: {rule}")
    show = ["mapa", "abertura_r", "fechamento_r", "area_min", "dice", "precision", "recall", "cal_fp_frac", "cal_components",
            "dice_broken_large", "dice_broken_small", "dice_contamination"]
    print(cand.sort_values("dice", ascending=False)[show].head(8).to_string(index=False, float_format=f))
    print(f"   ESCOLHIDA: {label}")
    print(grid.loc[[win], show].to_string(index=False, float_format=f))
    c2 = ["variante", "grupo", "n", "dice_mean", "precision_mean", "recall_mean", "dice_agg", "fp_frac_mean",
          "n_pred_components_mean", "empty_pred"]
    print("\n4) AVALIAÇÃO (registro), antes × depois da limpeza")
    print(summary.loc[summary.role == "evaluation", c2].to_string(index=False, float_format=f))
    print(f"\nSaídas em {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
