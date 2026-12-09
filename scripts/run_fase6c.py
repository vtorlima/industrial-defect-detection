"""Fase 6c — filtro de arcos finos: apaga os reflexos que seguem um anel da garrafa.

Uso (da raiz do repositório, com o ambiente do lock ativado; precisa de results/fase2/particao.csv
e results/fase5a/zonas.csv):

    python scripts/run_fase6c.py

Motivo: na reunião de 08/12, o professor e a equipe notaram que os falsos positivos das garrafas
boas parecem reflexos ao longo dos anéis internos. Um diagnóstico (só calibração, referência e
desenvolvimento) mostrou que esses reflexos são finos no raio: seguem um raio só, enquanto as
quebras atravessam vários. Estar perto de um anel não separa, porque as quebras ficam em cima
dos anéis.

O filtro mede a espessura radial de cada componente da máscara final da Fase 6b (percentil 90 −
percentil 10 da distância dos pixels ao centro da garrafa) e apaga os mais finos que um limiar.
O limiar sai da regra do config.yaml (seção `thin_arc_filter`), escrita antes de rodar.

Garrafas boas: as 30 de calibração e as 120 de referência, cada uma com o modelo do normal
refeito sem ela ("deixa um de fora"), para haver falsos positivos suficientes sem a avaliação.
A avaliação é medida no fim, só como registro, contra a Fase 6b.

Saídas em results/fase6c/: componentes.csv, grade.csv, metricas_por_imagem.csv, resumo.csv,
decisao.txt, exemplos_removidos.png, espessura.png
"""

from __future__ import annotations

import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pdi_defeitos import metrics, viz
from pdi_defeitos.config import load_config
from pdi_defeitos.pipeline import evaluate_masks, load_dataset
from pdi_defeitos.preprocess import denoise, sobel_magnitude
from pdi_defeitos.reference import ReferenceModel, zone_map
from pdi_defeitos.segment import calibrate_threshold, clean_mask, hysteresis, radial_thickness, remove_thin_arcs

TYPES = ["broken_large", "broken_small", "contamination"]


def main() -> int:
    cfg = load_config()
    rc, ec, tie = cfg["reference"], cfg["edges"], cfg["decision_tie"]
    fc, pl = cfg["thin_arc_filter"], cfg["pipeline"]
    q = tuple(fc["quantiles"])
    out_dir = cfg["root"] / "results" / "fase6c"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(cfg)
    ref, cal, dev, ev = (ds.ids(r) for r in ("reference", "calibration", "development", "evaluation"))
    zt = pd.read_csv(cfg["root"] / "results" / "fase5a" / "zonas.csv")
    zones = zone_map(ds.roi.shape, ds.target, zt.r_fim_px.iloc[:-1].tolist())
    center = ds.target

    # Mapa máximo (Fases 4 e 6) com o modelo das 120; nas de referência, "deixa um de fora"
    imgs = {s: ds.aligned(denoise(ds.gray[s], **pl["denoise"]), s).astype(np.float64) for s in ref + cal + dev + ev}
    grads = {s: sobel_magnitude(im) for s, im in imgs.items()}
    istack = np.stack([imgs[s] for s in ref])
    gstack = np.stack([grads[s] for s in ref])
    model = ReferenceModel.fit(istack, center, ds.radius, rc["roi_frac"], rc["eps"])
    gmodel = ReferenceModel.fit(gstack, center, ds.radius, rc["roi_frac"], ec["grad_eps"])
    zmap = {s: np.maximum(model.anomaly_map(imgs[s]), gmodel.anomaly_map(grads[s])) for s in cal + dev + ev}
    for i, s in enumerate(ref):
        zmap[s] = np.maximum(model.leave_one_out(istack, i).anomaly_map(imgs[s]),
                             gmodel.leave_one_out(gstack, i).anomaly_map(grads[s]))

    # Máscara final da Fase 6b (limiares calibrados nas 30 de calibração, como na 6b)
    cal_maps = [zmap[s] for s in cal]
    tp, mo = pl["threshold_percentiles"], pl["morphology"]
    high = calibrate_threshold(cal_maps, ds.roi, tp["high"], zones)[0]
    low = calibrate_threshold(cal_maps, ds.roi, tp["low"], zones)[0]
    base = {s: clean_mask(hysteresis(z, high, low, ds.roi), ds.roi, mo["open_r"], mo["close_r"], mo["min_area"])
            for s, z in zmap.items()}

    # Componentes de calibração, referência e desenvolvimento, com a espessura de cada um
    group = {s: "calibracao" for s in cal} | {s: "referencia" for s in ref} | {s: "desenvolvimento" for s in dev}
    comps = []
    for s, g in group.items():
        n, lab = cv2.connectedComponents(base[s], connectivity=8)
        gt = ds.aligned_gt(s) > 0 if g == "desenvolvimento" else None
        for k in range(1, n):
            c = lab == k
            comps.append({"sample_id": s, "grupo": g, "area": int(c.sum()),
                          "toca_defeito": bool((gt & c).any()) if gt is not None else False,
                          "espessura_radial": radial_thickness(c, center, q), "z_max": float(zmap[s][c].max())})
    comps = pd.DataFrame(comps)
    false_good = comps[comps.grupo.isin(["calibracao", "referencia"])]
    defects = comps[comps.toca_defeito]

    # --- Grade de limiares ------------------------------------------------------------------
    good_ids = cal + ref
    rows = []
    for t in [0] + list(fc["max_thickness_px"]):
        masks = {s: remove_thin_arcs(base[s], center, t, q)[0] for s in good_ids + dev}
        ev_dev = evaluate_masks(ds, masks)
        roi = ds.roi > 0
        rows.append({
            "limiar_px": t,
            "comp_falsos_removidos": int((false_good.espessura_radial < t).sum()),
            "frac_falsos_removidos": float((false_good.espessura_radial < t).mean()),
            "defeitos_removidos": int((defects.espessura_radial < t).sum()),
            "boas_limpas_calibracao": sum(not masks[s].any() for s in cal),
            "boas_limpas_referencia": sum(not masks[s].any() for s in ref),
            "fp_frac_calibracao": float(np.mean([(masks[s].astype(bool) & roi).sum() / roi.sum() for s in cal])),
            "fp_frac_referencia": float(np.mean([(masks[s].astype(bool) & roi).sum() / roi.sum() for s in ref])),
            **{k: ev_dev[k] for k in ["dice", "precision", "recall"]},
            **{f"dice_{tt}": ev_dev[f"dice_{tt}"] for tt in TYPES},
        })
    grid = pd.DataFrame(rows)
    d0 = grid.loc[grid.limiar_px == 0, "dice"].iloc[0]
    grid["elegivel"] = (grid.defeitos_removidos == 0) & (grid.dice >= d0 - tie)
    cand = grid[(grid.limiar_px > 0) & grid.elegivel]
    if len(cand):
        top = cand.frac_falsos_removidos.max()
        t_star = int(cand[cand.frac_falsos_removidos >= top - fc["tie_frac"]].limiar_px.min())
        rule = (f"{len(cand)} de {len(fc['max_thickness_px'])} limiares elegíveis; maior fração removida {top:.2f}; "
                f"vence o menor limiar a até {fc['tie_frac']} dela")
    else:
        t_star = 0
        rule = "nenhum limiar elegível: fica sem filtro"
    grid["escolhido"] = grid.limiar_px == t_star
    grid.to_csv(out_dir / "grade.csv", index=False, float_format="%.4f", lineterminator="\n")
    comps["removido"] = comps.espessura_radial < t_star
    comps.to_csv(out_dir / "componentes.csv", index=False, float_format="%.3f", lineterminator="\n")
    w = grid[grid.escolhido].iloc[0]

    # --- Avaliação (registro): Fase 6b × Fase 6c -----------------------------------------------
    final = {"Fase 6b": {s: base[s] for s in dev + ev},
             "Fase 6c": {s: remove_thin_arcs(base[s], center, t_star, q)[0] for s in dev + ev}}
    per = []
    for v, masks in final.items():
        for row in ds.part[ds.part.role.isin(["development", "evaluation"])].itertuples():
            per.append({"variante": v, "sample_id": row.sample_id, "role": row.role, "split": row.split,
                        "defect_type": row.defect_type,
                        **metrics.image_metrics(masks[row.sample_id], ds.aligned_gt(row.sample_id), ds.roi)})
    per = pd.DataFrame(per)
    per.to_csv(out_dir / "metricas_por_imagem.csv", index=False, float_format="%.5f", lineterminator="\n")
    per["grupo"] = np.where(per.defect_type == "good", "good_" + per.split, per.defect_type)
    summ = []
    for (v, role), g in per.groupby(["variante", "role"]):
        for frame in (g, g[g.defect_type != "good"].assign(grupo="defeituosas")):
            s_ = metrics.summarize(frame, by="grupo").reset_index()
            s_.insert(0, "role", role)
            s_.insert(0, "variante", v)
            summ.append(s_)
    summary = pd.concat(summ, ignore_index=True)
    summary.to_csv(out_dir / "resumo.csv", index=False, float_format="%.4f", lineterminator="\n")
    # Componentes que tocavam o defeito na avaliação e foram apagados (só registro)
    lost_eval = []
    for s in ev:
        gt = ds.aligned_gt(s) > 0
        if not gt.any():
            continue
        n, lab = cv2.connectedComponents(base[s], connectivity=8)
        for k in range(1, n):
            c = lab == k
            if (gt & c).any() and radial_thickness(c, center, q) < t_star:
                lost_eval.append(s)

    # --- Decisão por escrito --------------------------------------------------------------------
    lines = [
        "Fase 6c — decisão (regra do config.yaml, seção thin_arc_filter, fixada antes de rodar)",
        "",
        f"Componentes falsos nas boas: {len(false_good)} ({(false_good.grupo == 'calibracao').sum()} na calibração, "
        f"{(false_good.grupo == 'referencia').sum()} na referência \"deixa um de fora\"); "
        f"espessura radial mediana {false_good.espessura_radial.median():.1f} px.",
        f"Componentes de defeito no desenvolvimento: {len(defects)}; espessura mínima "
        f"{defects.espessura_radial.min():.1f} px, mediana {defects.espessura_radial.median():.1f} px.",
        "",
        f"Regra: {rule}.",
        f"  Escolhido: espessura radial < {t_star} px é apagada.",
        f"  Remove {int(w.comp_falsos_removidos)} de {len(false_good)} componentes falsos ({w.frac_falsos_removidos:.0%}); "
        f"boas limpas: calibração {int(w.boas_limpas_calibracao)}/30, referência {int(w.boas_limpas_referencia)}/120 "
        f"(sem filtro: {int(grid.boas_limpas_calibracao.iloc[0])}/30 e {int(grid.boas_limpas_referencia.iloc[0])}/120).",
        f"  Desenvolvimento: Dice {d0:.4f} -> {w.dice:.4f}; nenhum componente de defeito removido.",
        "",
        f"Registro na avaliação: componentes que tocavam o defeito e foram apagados: {len(lost_eval)}"
        + (f" ({', '.join(lost_eval)})" if lost_eval else "") + ".",
    ]
    (out_dir / "decisao.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Figuras --------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.arange(0, max(comps.espessura_radial.max(), 30) + 2, 2)
    ax.hist(false_good.espessura_radial, bins=bins, alpha=0.7, label=f"falsos nas boas ({len(false_good)})")
    ax.hist(defects.espessura_radial, bins=bins, alpha=0.8, color="#d62728",
            label=f"defeitos do desenvolvimento ({len(defects)})")
    if t_star:
        ax.axvline(t_star, color="k", ls="--", lw=1, label=f"limiar escolhido ({t_star} px)")
    ax.set_xlabel("espessura radial do componente (px)")
    ax.set_ylabel("componentes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "espessura.png", dpi=100)

    removed = comps[comps.removido].sort_values("area", ascending=False).drop_duplicates("sample_id").head(6)
    ex = removed.sample_id.tolist()
    if ex:
        fig = viz.panel_grid(
            [[imgs[s], base[s], final_or(base[s], center, t_star, q)] for s in ex],
            [s.split("/", 1)[1] for s in ex], ["imagem alinhada", "Fase 6b", "Fase 6c"],
            cmaps=["gray"] * 3, vmax=[255, 1, 1])
        fig.savefig(out_dir / "exemplos_removidos.png", dpi=100)

    pd.set_option("display.width", 240)
    print("\n".join(lines))
    print("\nGrade")
    print(grid.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    c2 = ["variante", "grupo", "n", "dice_mean", "precision_mean", "recall_mean", "fp_frac_mean",
          "n_pred_components_mean", "empty_pred"]
    print("\nAVALIAÇÃO (registro)")
    print(summary.loc[summary.role == "evaluation", c2].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaídas em {out_dir}")
    return 0


def final_or(mask, center, t, q):
    return remove_thin_arcs(mask, center, t, q)[0]


if __name__ == "__main__":
    sys.exit(main())
