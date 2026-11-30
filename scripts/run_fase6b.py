"""Fase 6b — morfologia ampliada e percentis por zona, no mapa máximo da Fase 6.

Uso (da raiz do repositório, com o ambiente do lock ativado; precisa de results/fase2/particao.csv
e results/fase5a/zonas.csv):

    python scripts/run_fase6b.py

Motivo: uma exploração fora do protocolo (30/11, OpenCV 5.0, sem regra escrita antes) indicou
dois ganhos sobre a Fase 6: um fechamento bem maior (r = 10, na borda da grade explorada) e um
limiar mais alto no fundo, a zona com mais falsos positivos depois da limpeza. Este script refaz
as duas coisas com as regras do config.yaml (seção `morphology_6b`), fixadas antes de rodar.

Etapa 1 — grade global: limiar baixo da histerese × abertura × fechamento × remoção, com o mesmo
  percentil em todas as zonas. Regra da Fase 6: no máximo 0,5% de pixels marcados nas boas de
  calibração; entre as que respeitam, maior Dice no desenvolvimento; empate -> a mais simples.
Etapa 2 — percentis por zona, só com as boas de calibração: em cada zona, o par (alto, baixo)
  que usa todo o orçamento de 0,5% da zona sem passar dele. Adotado só se o Dice no
  desenvolvimento subir pelo menos decision_tie sem nenhum tipo cair mais que decision_tie.

A avaliação é medida no fim, só como registro, contra a escolha oficial da Fase 6.

Saídas em results/fase6b/: grade_global.csv, curva_fechamento.csv, ajuste_zonas.csv,
percentis_zona.csv, comparacao_desenvolvimento.csv, metricas_por_imagem.csv, resumo.csv,
decisao.txt, exemplos_desenvolvimento.png
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

from pdi_defeitos import metrics, viz
from pdi_defeitos.config import load_config
from pdi_defeitos.pipeline import evaluate_masks, load_dataset
from pdi_defeitos.preprocess import denoise, sobel_magnitude
from pdi_defeitos.reference import ReferenceModel, zone_map
from pdi_defeitos.segment import calibrate_threshold, clean_mask, hysteresis

TYPES = ["broken_large", "broken_small", "contamination"]


def zone_fp(masks: dict, ids: list[str], roi: np.ndarray, zones: np.ndarray, n_zones: int) -> list[float]:
    """Fração média de cada zona marcada nas imagens `ids` (boas): um valor por zona."""
    r = roi > 0
    out = []
    for z in range(n_zones):
        sel = r & (zones == z)
        out.append(float(np.mean([(masks[s].astype(bool) & sel).sum() / sel.sum() for s in ids])))
    return out


def main() -> int:
    cfg = load_config()
    rc, ec, tie = cfg["reference"], cfg["edges"], cfg["decision_tie"]
    mc, m6 = cfg["morphology_6b"], cfg["morphology"]
    pl = cfg["pipeline"]
    q_high, budget = rc["threshold_percentile"], m6["max_cal_fp_frac"]
    out_dir = cfg["root"] / "results" / "fase6b"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(cfg)
    ref_ids, cal_ids, dev_ids, eval_ids = (ds.ids(r) for r in ("reference", "calibration", "development", "evaluation"))
    used = cal_ids + dev_ids + eval_ids
    zt = pd.read_csv(cfg["root"] / "results" / "fase5a" / "zonas.csv")
    zone_names = zt.zona.tolist()
    nz = len(zone_names)
    zones = zone_map(ds.roi.shape, ds.target, zt.r_fim_px.iloc[:-1].tolist())

    # Mapa máximo (Fases 4 e 6): max(z da intensidade, z da magnitude do Sobel)
    imgs = {s: ds.aligned(denoise(ds.gray[s], **pl["denoise"]), s) for s in ref_ids + used}
    model = ReferenceModel.fit(np.stack([imgs[s] for s in ref_ids]), ds.target, ds.radius, rc["roi_frac"], rc["eps"])
    grads = {s: sobel_magnitude(im) for s, im in imgs.items()}
    gmodel = ReferenceModel.fit(np.stack([grads[s] for s in ref_ids]), ds.target, ds.radius, rc["roi_frac"], ec["grad_eps"])
    zmap = {s: np.maximum(model.anomaly_map(imgs[s]), gmodel.anomaly_map(grads[s])) for s in used}
    cal_maps = [zmap[s] for s in cal_ids]

    def masks_for(high_p, low_p, o, c, a, ids):
        """Máscara final: limiar por zona (percentis por zona ou um só), histerese e limpeza."""
        high = calibrate_threshold(cal_maps, ds.roi, high_p, zones)[0]
        low = calibrate_threshold(cal_maps, ds.roi, low_p, zones)[0]
        return {s: clean_mask(hysteresis(zmap[s], high, low, ds.roi), ds.roi, o, c, a) for s in ids}

    def describe(masks):
        r = evaluate_masks(ds, masks)
        fz = zone_fp(masks, cal_ids, ds.roi, zones, nz)
        return {k: r[k] for k in ["dice", "precision", "recall", "cal_fp_frac", "cal_components"]} | \
               {f"dice_{t}": r[f"dice_{t}"] for t in TYPES} | {f"fp_{n}": v for n, v in zip(zone_names, fz)}

    # --- Etapa 1: grade global ------------------------------------------------------------
    rows = []
    hyst = {}
    for lp in mc["low_percentile"]:
        high = calibrate_threshold(cal_maps, ds.roi, q_high, zones)[0]
        low = calibrate_threshold(cal_maps, ds.roi, lp, zones)[0]
        hyst[lp] = {s: hysteresis(zmap[s], high, low, ds.roi) for s in cal_ids + dev_ids}
    combos = list(itertools.product(mc["low_percentile"], mc["open_r"], mc["close_r"], mc["min_area"]))
    for lp, o, c, a in tqdm(combos, desc="Etapa 1"):
        masks = {s: clean_mask(hyst[lp][s], ds.roi, o, c, a) for s in cal_ids + dev_ids}
        rows.append({"baixo": lp, "abertura_r": o, "fechamento_r": c, "area_min": a, **describe(masks)})
    grid = pd.DataFrame(rows)
    ok = grid[grid.cal_fp_frac <= budget]
    if len(ok):
        top = ok.dice.max()
        pool = ok[ok.dice >= top - tie].assign(_r=lambda d: d.abertura_r + d.fechamento_r)
        win = pool.sort_values(["_r", "area_min", "baixo"], ascending=[True, True, False]).index[0]
        rule1 = (f"{len(ok)} de {len(grid)} combinações respeitam <= {budget:.1%} nas boas de calibração; "
                 f"maior Dice {top:.3f}; vence a mais simples a até {tie} dele")
    else:
        top = grid.dice.max()
        win = grid[grid.dice >= top - tie].sort_values("cal_fp_frac").index[0]
        rule1 = "nenhuma combinação respeita a restrição; vence a de menos pixels marcados perto do maior Dice"
    grid["escolhida"] = grid.index == win
    grid.to_csv(out_dir / "grade_global.csv", index=False, float_format="%.4f", lineterminator="\n")
    w1 = grid.loc[win]
    lp1, o1, c1, a1 = float(w1.baixo), int(w1.abertura_r), int(w1.fechamento_r), int(w1.area_min)
    on_border = c1 == max(mc["close_r"])

    # Curva do fechamento com o resto da escolha fixo (para ver se a grade cobre o máximo)
    curve = grid[(grid.baixo == lp1) & (grid.abertura_r == o1) & (grid.area_min == a1)].sort_values("fechamento_r")
    curve.to_csv(out_dir / "curva_fechamento.csv", index=False, float_format="%.4f", lineterminator="\n")

    # --- Etapa 2: percentis por zona, só calibração ------------------------------------------
    pairs = [(h, l) for h in mc["zone_pairs"]["high"] for l in mc["zone_pairs"]["low"] if l <= h]
    zb = mc["max_zone_fp_frac"]
    hp, lw = [q_high] * nz, [lp1] * nz
    log = []
    for rnd in range(1, mc["max_rounds"] + 1):
        changed = False
        for z in range(nz):
            cands = []
            for h, l in pairs:
                hh, ll = hp.copy(), lw.copy()
                hh[z], ll[z] = h, l
                m = masks_for(hh, ll, o1, c1, a1, cal_ids)
                cands.append((zone_fp(m, cal_ids, ds.roi, zones, nz)[z], h, l))
            inside = [c for c in cands if c[0] <= zb]
            if inside:
                best = sorted(inside, key=lambda c: (-c[0], -c[1], -c[2]))[0]
            else:
                best = sorted(cands, key=lambda c: (c[0], -c[1], -c[2]))[0]
            for fp, h, l in cands:
                log.append({"rodada": rnd, "zona": zone_names[z], "alto": h, "baixo": l, "fp_zona": fp,
                            "escolhido": (h, l) == best[1:]})
            if (hp[z], lw[z]) != best[1:]:
                hp[z], lw[z] = best[1:]
                changed = True
        if not changed:
            break
    pd.DataFrame(log).to_csv(out_dir / "ajuste_zonas.csv", index=False, float_format="%.5f", lineterminator="\n")
    n_rounds = rnd

    # --- Comparação no desenvolvimento e adoção -------------------------------------------------
    # A escolha da Fase 6 vem do CSV dela (a seção `pipeline` passa a guardar a da Fase 6b)
    g6 = pd.read_csv(cfg["root"] / "results" / "fase6" / "grade_desenvolvimento.csv")
    off = g6[g6.escolhida].iloc[0]
    variants = {
        "Fase 6 (oficial)": ([q_high] * nz, [pl["hysteresis_low_percentile"]] * nz, int(off.abertura_r),
                             int(off.fechamento_r), int(off.area_min)),
        "Etapa 1 (grade global)": ([q_high] * nz, [lp1] * nz, o1, c1, a1),
        "Etapa 2 (percentis por zona)": (hp, lw, o1, c1, a1),
    }
    comp = pd.DataFrame([{"variante": v, **describe(masks_for(*p, cal_ids + dev_ids))} for v, p in variants.items()])
    comp.to_csv(out_dir / "comparacao_desenvolvimento.csv", index=False, float_format="%.4f", lineterminator="\n")
    e1, e2 = comp.iloc[1], comp.iloc[2]
    gain = e2.dice - e1.dice
    worst = min(e2[f"dice_{t}"] - e1[f"dice_{t}"] for t in TYPES)
    adopt = gain >= tie and worst >= -tie
    chosen = "Etapa 2 (percentis por zona)" if adopt else "Etapa 1 (grade global)"
    hp_f, lw_f = (hp, lw) if adopt else ([q_high] * nz, [lp1] * nz)

    thr_hi = calibrate_threshold(cal_maps, ds.roi, hp_f, zones)[1]
    thr_lo = calibrate_threshold(cal_maps, ds.roi, lw_f, zones)[1]
    final_cal = masks_for(hp_f, lw_f, o1, c1, a1, cal_ids)
    pz = pd.DataFrame({"zona": zone_names, "alto": hp_f, "baixo": lw_f, "limiar_alto": thr_hi, "limiar_baixo": thr_lo,
                       "fp_zona_calibracao": zone_fp(final_cal, cal_ids, ds.roi, zones, nz),
                       "etapa2_alto": hp, "etapa2_baixo": lw})
    pz.to_csv(out_dir / "percentis_zona.csv", index=False, float_format="%.4f", lineterminator="\n")

    # --- Avaliação (registro): Fase 6 oficial × escolha da Fase 6b ---------------------------
    final = {"Fase 6 (oficial)": masks_for(*variants["Fase 6 (oficial)"], dev_ids + eval_ids),
             "Fase 6b": masks_for(hp_f, lw_f, o1, c1, a1, dev_ids + eval_ids)}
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
            s = metrics.summarize(frame, by="grupo").reset_index()
            s.insert(0, "role", role)
            s.insert(0, "variante", v)
            summ.append(s)
    summary = pd.concat(summ, ignore_index=True)
    summary.to_csv(out_dir / "resumo.csv", index=False, float_format="%.4f", lineterminator="\n")

    # --- Decisão por escrito ------------------------------------------------------------------
    pairs_txt = ", ".join(f"{n} {h}/{l}" for n, h, l in zip(zone_names, hp, lw))
    lines = [
        "Fase 6b — decisão (regras do config.yaml, seção morphology_6b, fixadas antes de rodar)",
        "",
        f"Etapa 1: {rule1}.",
        f"  Escolhida: limiar baixo p{lp1:g}, abertura r = {o1}, fechamento r = {c1}, remoção < {a1} px.",
        f"  Dice {w1.dice:.3f}, precisão {w1.precision:.3f}, recall {w1.recall:.3f}; "
        f"{w1.cal_fp_frac:.2%} marcado nas boas de calibração.",
        ("  ATENÇÃO: o fechamento escolhido é o maior da grade (limite da grade, registrado; a grade não é ampliada)."
         if on_border else f"  O fechamento escolhido fica dentro da grade (máximo testado: r = {max(mc['close_r'])})."),
        "",
        f"Etapa 2 (só calibração, {n_rounds} rodada(s)): pares alto/baixo por zona: {pairs_txt}.",
        f"  Dice no desenvolvimento {e1.dice:.4f} -> {e2.dice:.4f} (ganho {gain:+.4f}; mínimo exigido {tie}); "
        f"pior variação por tipo {worst:+.4f} (limite -{tie}).",
        f"  {'ADOTADA' if adopt else 'NÃO ADOTADA'}: fica a {chosen}.",
    ]
    (out_dir / "decisao.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Figura ---------------------------------------------------------------------------------
    fig = viz.panel_grid(
        [[imgs[s], ds.aligned_gt(s), final["Fase 6 (oficial)"][s], final["Fase 6b"][s]] for s in dev_ids],
        [s.split("/", 1)[1] for s in dev_ids],
        ["imagem alinhada", "GT", "Fase 6 (oficial)", "Fase 6b"],
        cmaps=["gray"] * 4, vmax=[255, 1, 1, 1],
    )
    fig.savefig(out_dir / "exemplos_desenvolvimento.png", dpi=100)

    pd.set_option("display.width", 240)
    f = lambda v: f"{v:.3f}"
    show = ["baixo", "abertura_r", "fechamento_r", "area_min", "dice", "precision", "recall", "cal_fp_frac",
            *[f"dice_{t}" for t in TYPES]]
    print("\n".join(lines))
    print("\n1) Etapa 1, melhores que respeitam a restrição")
    print(ok.sort_values("dice", ascending=False)[show].head(10).to_string(index=False, float_format=f))
    print("\n   Curva do fechamento (resto fixo)")
    print(curve[["fechamento_r", "dice", "cal_fp_frac", *[f"dice_{t}" for t in TYPES]]].to_string(index=False, float_format=f))
    print("\n2) Desenvolvimento e calibração")
    print(comp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n3) Percentis por zona")
    print(pz.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    c2 = ["variante", "grupo", "n", "dice_mean", "precision_mean", "recall_mean", "fp_frac_mean",
          "n_pred_components_mean", "empty_pred"]
    print("\n4) AVALIAÇÃO (registro)")
    print(summary.loc[summary.role == "evaluation", c2].to_string(index=False, float_format=f))
    print(f"\nSaídas em {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
