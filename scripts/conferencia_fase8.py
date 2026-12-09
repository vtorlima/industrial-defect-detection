"""Conferência antes da Fase 8: a máscara de ANTES da limpeza separa garrafa boa de defeituosa?

Uso (da raiz do repositório, com o ambiente do lock ativado; precisa de results/fase2/particao.csv
e results/fase5a/zonas.csv):

    python scripts/conferencia_fase8.py

Motivo: na Fase 8 decidimos que o classificador do binário vê todas as imagens, com um bloco de
atributos `pre_` medido na máscara depois da histerese e antes da morfologia e do filtro de arcos.
Assim ele pode tanto devolver à classe "boa" uma garrafa com reflexo que sobreviveu à limpeza
quanto recuperar um defeito que a limpeza apagou. Esta conferência mede, antes de escrever o
features.py, se esses atributos carregam a informação esperada (o diagnóstico da Fase 6c apontava
que sim: reflexos finos e com z baixo, defeitos grossos e com z alto).

Não escolhe nada: só mede. Garrafas boas: as 30 de calibração e as 120 de referência, cada uma com o
modelo do normal refeito sem ela ("deixa um de fora"), como na Fase 6c. Defeituosas: as 9 de
desenvolvimento. A avaliação não é tocada.

Um vetor por imagem, agregando os componentes da máscara de antes da limpeza: número de componentes,
área total, área do maior, z máximo, maior espessura radial, e área e espessura do componente de z
mais alto. Também mede os componentes um a um, para ver se separam sem agregar.

Saídas em results/fase8/: conferencia_pre_imagens.csv, conferencia_pre_componentes.csv,
conferencia_pre.txt
"""

from __future__ import annotations

import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pdi_defeitos.config import load_config
from pdi_defeitos.pipeline import load_dataset
from pdi_defeitos.preprocess import denoise, sobel_magnitude
from pdi_defeitos.reference import ReferenceModel, zone_map
from pdi_defeitos.segment import calibrate_threshold, clean_mask, hysteresis, radial_thickness, remove_thin_arcs

GROUPS = ["calibracao", "referencia", "desenvolvimento"]


def main() -> int:
    cfg = load_config()
    rc, ec, pl = cfg["reference"], cfg["edges"], cfg["pipeline"]
    q = tuple(cfg["thin_arc_filter"]["quantiles"])
    out_dir = cfg["root"] / "results" / "fase8"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(cfg)
    ref, cal, dev = (ds.ids(r) for r in ("reference", "calibration", "development"))
    zt = pd.read_csv(cfg["root"] / "results" / "fase5a" / "zonas.csv")
    zones = zone_map(ds.roi.shape, ds.target, zt.r_fim_px.iloc[:-1].tolist())
    center = ds.target
    types = ds.part.set_index("sample_id").defect_type

    # Mapa máximo com o modelo das 120; nas de referência, "deixa um de fora" (igual à Fase 6c)
    imgs = {s: ds.aligned(denoise(ds.gray[s], **pl["denoise"]), s).astype(np.float64) for s in ref + cal + dev}
    grads = {s: sobel_magnitude(im) for s, im in imgs.items()}
    istack = np.stack([imgs[s] for s in ref])
    gstack = np.stack([grads[s] for s in ref])
    model = ReferenceModel.fit(istack, center, ds.radius, rc["roi_frac"], rc["eps"])
    gmodel = ReferenceModel.fit(gstack, center, ds.radius, rc["roi_frac"], ec["grad_eps"])
    zmap = {s: np.maximum(model.anomaly_map(imgs[s]), gmodel.anomaly_map(grads[s])) for s in cal + dev}
    for i, s in enumerate(ref):
        zmap[s] = np.maximum(model.leave_one_out(istack, i).anomaly_map(imgs[s]),
                             gmodel.leave_one_out(gstack, i).anomaly_map(grads[s]))

    tp, mo = pl["threshold_percentiles"], pl["morphology"]
    cal_maps = [zmap[s] for s in cal]
    high = calibrate_threshold(cal_maps, ds.roi, tp["high"], zones)[0]
    low = calibrate_threshold(cal_maps, ds.roi, tp["low"], zones)[0]

    group = {s: "calibracao" for s in cal} | {s: "referencia" for s in ref} | {s: "desenvolvimento" for s in dev}
    rows, comps = [], []
    for s, g in group.items():
        pre = hysteresis(zmap[s], high, low, ds.roi)
        final = remove_thin_arcs(clean_mask(pre, ds.roi, mo["open_r"], mo["close_r"], mo["min_area"]),
                                 center, pl["thin_arcs"]["max_thickness_px"], q)[0]
        gt = ds.aligned_gt(s) > 0 if g == "desenvolvimento" else None
        n, lab = cv2.connectedComponents(pre.astype(np.uint8), connectivity=8)
        cs = []
        for k in range(1, n):
            c = lab == k
            cs.append({"area": int(c.sum()), "z_max": float(zmap[s][c].max()),
                       "espessura_radial": radial_thickness(c, center, q),
                       "toca_defeito": bool((gt & c).any()) if gt is not None else False})
        comps += [{"sample_id": s, "grupo": g, **c} for c in cs]
        top = max(cs, key=lambda c: c["z_max"]) if cs else None
        rows.append({
            "sample_id": s, "grupo": g, "defect_type": types[s], "defeituosa": int(g == "desenvolvimento"),
            "final_vazia": int(not final.any()),
            "pre_n_comp": len(cs),
            "pre_area_total": sum(c["area"] for c in cs),
            "pre_area_maior": max((c["area"] for c in cs), default=0),
            "pre_z_max": top["z_max"] if top else 0.0,
            "pre_esp_max": max((c["espessura_radial"] for c in cs), default=0.0),
            "pre_area_topz": top["area"] if top else 0,
            "pre_esp_topz": top["espessura_radial"] if top else 0.0,
        })
    img = pd.DataFrame(rows)
    comps = pd.DataFrame(comps)
    img.to_csv(out_dir / "conferencia_pre_imagens.csv", index=False, float_format="%.3f", lineterminator="\n")
    comps.to_csv(out_dir / "conferencia_pre_componentes.csv", index=False, float_format="%.3f",
                 lineterminator="\n")

    # --- Resumo ---------------------------------------------------------------------------------
    feats = [c for c in img.columns if c.startswith("pre_")]
    good, bad = img[img.defeituosa == 0], img[img.defeituosa == 1]
    lines = ["Conferência antes da Fase 8 — máscara depois da histerese, antes da limpeza",
             f"Boas: {len(good)} (30 calibração + 120 referência \"deixa um de fora\"); "
             f"defeituosas: {len(bad)} (desenvolvimento). Avaliação não tocada.", "",
             "Por imagem: mediana (mín–máx) e AUC boa × defeituosa"]
    for f in feats:
        parts = [f"{g[:4]} {img[img.grupo == g][f].median():.1f} ({img[img.grupo == g][f].min():.1f}–"
                 f"{img[img.grupo == g][f].max():.1f})" for g in GROUPS]
        lines.append(f"  {f:15s} " + " | ".join(parts) + f" | AUC {roc_auc_score(img.defeituosa, img[f]):.3f}")
    lines += ["",
              f"z máximo: maior entre as boas {good.pre_z_max.max():.2f} ({good.loc[good.pre_z_max.idxmax(), 'sample_id']}), "
              f"menor entre as defeituosas {bad.pre_z_max.min():.2f} ({bad.loc[bad.pre_z_max.idxmin(), 'sample_id']}).",
              f"Defeituosas do desenvolvimento com máscara final vazia: {bad.final_vazia.sum()} de {len(bad)} "
              "(por isso esta conferência não mostra a recuperação de defeitos apagados pela limpeza).", "",
              f"Boas que ainda saem marcadas depois da Fase 6c: {(good.final_vazia == 0).sum()} de {len(good)}"]
    for r in good[good.final_vazia == 0].itertuples():
        lines.append(f"  {r.sample_id}: z máx {r.pre_z_max:.2f}, componente de z mais alto com "
                     f"{r.pre_area_topz} px e espessura {r.pre_esp_topz:.1f} px")
    cd, cf = comps[comps.toca_defeito], comps[~comps.toca_defeito]
    lines += ["", f"Componentes um a um: {len(cd)} de defeito (desenvolvimento) × {len(cf)} falsos"]
    for f in ["area", "z_max", "espessura_radial"]:
        lines.append(f"  {f:16s} defeito: mediana {cd[f].median():.1f}, mín {cd[f].min():.1f} | "
                     f"falsos: mediana {cf[f].median():.1f}, p95 {cf[f].quantile(0.95):.1f}, máx {cf[f].max():.1f}")
    (out_dir / "conferencia_pre.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaídas em {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
