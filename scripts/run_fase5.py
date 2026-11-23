"""Fase 5 — segmentação (Experimento 1): Método A (referência + limiar) × Método B (K-means).

Uso (da raiz do repositório, com o ambiente ativado; precisa de results/fase2/particao.csv
e results/fase5a/zonas.csv):

    python scripts/run_fase5.py

Pergunta: é preciso um modelo do normal para localizar o defeito, ou ele se destaca
dentro da própria imagem?

Método A, uma mudança por vez, nos dois mapas que seguem da Fase 4 (intensidade e máximo
com o Sobel; a escolha entre eles é da Fase 6):
  A0 limiar único    percentil de z nas 30 boas de calibração, na ROI inteira (Fase 3)
  A1 limiar por zona o mesmo percentil dentro de cada zona da Fase 5a
  + histerese        sobre o vencedor: sementes acima do limiar, crescimento pelos vizinhos
                     acima de um limiar baixo (outro percentil da calibração, mesmas zonas)
Método B: K-means em cada imagem (L, a, b, desvio local de L, raio normalizado, padronizados
pelas garrafas de referência). Um grupo é defeito se o seu centro estiver longe de todos os
centros dos grupos das 120 garrafas de referência; o corte é o mesmo percentil, agora das
distâncias dos grupos das 30 boas de calibração.

Regras de decisão: no config.yaml, seção `segmentation`, fixadas antes de rodar. Todas as
escolhas usam só o desenvolvimento (9 defeituosas) e a calibração. A avaliação (133 imagens)
é medida no fim, com as escolhas já feitas, e serve para o relatório, não para escolher.

Saídas em results/fase5/: variantes_desenvolvimento.csv, limiares.csv,
metricas_por_imagem.csv, resumo.csv, exemplos_desenvolvimento.png
"""

from __future__ import annotations

import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from pdi_defeitos import metrics, viz
from pdi_defeitos.config import load_config
from pdi_defeitos.io import load_sample
from pdi_defeitos.pipeline import evaluate_map, evaluate_masks, load_dataset
from pdi_defeitos.preprocess import denoise, sobel_magnitude
from pdi_defeitos.reference import ReferenceModel, translate, zone_map
from pdi_defeitos.segment import (calibrate_threshold, center_distance, clusters_to_mask, hysteresis, kmeans_centers,
                                  pixel_features)
from pdi_defeitos.stats import radial_distance

METRICS = ["dice", "iou", "precision", "recall", "n_pred_components", "cal_components", "cal_fp_frac"]


def main() -> int:
    cfg = load_config()
    rc, ec, sc, tie = cfg["reference"], cfg["edges"], cfg["segmentation"], cfg["decision_tie"]
    q, seed = rc["threshold_percentile"], cfg["seed"]
    out_dir = cfg["root"] / "results" / "fase5"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(cfg)
    roi = ds.roi > 0
    ref_ids, cal_ids, dev_ids = ds.ids("reference"), ds.ids("calibration"), ds.ids("development")
    eval_ids = ds.ids("evaluation")
    used = cal_ids + dev_ids + eval_ids

    # Zonas da Fase 5a (fronteiras medidas na garrafa média, mesmo centro e alinhamento)
    zt = pd.read_csv(cfg["root"] / "results" / "fase5a" / "zonas.csv")
    zones = zone_map(ds.roi.shape, ds.target, zt.r_fim_px.iloc[:-1].tolist())
    zone_names = zt.zona.tolist()

    # Mapas da Fase 4: Gaussiano do pipeline, alinhamento, z de intensidade e máximo com o z do gradiente
    imgs = {s: ds.aligned(denoise(ds.gray[s], **cfg["pipeline"]["denoise"]), s) for s in ref_ids + used}
    model = ReferenceModel.fit(np.stack([imgs[s] for s in ref_ids]), ds.target, ds.radius, rc["roi_frac"], rc["eps"])
    grads = {s: sobel_magnitude(im) for s, im in imgs.items()}
    gmodel = ReferenceModel.fit(np.stack([grads[s] for s in ref_ids]), ds.target, ds.radius, rc["roi_frac"], ec["grad_eps"])
    z_int = {s: model.anomaly_map(imgs[s]) for s in used}
    maps = {"intensidade": z_int, "maximo": {s: np.maximum(z_int[s], gmodel.anomaly_map(grads[s])) for s in used}}

    rows, chosen_a, thr_rows = [], {}, []

    def cal_maps(m):
        return [maps[m][s] for s in cal_ids]

    # --- Método A -----------------------------------------------------------------------
    for m in cfg["pipeline"]["anomaly_maps_fase5"]:
        res = {}
        for name, zz in (("único", None), ("por zona", zones)):
            r = evaluate_map(ds, maps[m], q, zones=zz)
            thr_map, _ = calibrate_threshold(cal_maps(m), ds.roi, q, zz)
            masks = {s: (maps[m][s] >= thr_map) & roi for s in cal_ids + dev_ids}
            res[name] = {**evaluate_masks(ds, masks), "auroc": r["auroc"], "sep": r["sep"], "thr": r["thr"]}
        a0, a1 = res["único"], res["por zona"]
        if abs(a1["dice"] - a0["dice"]) >= tie:
            win = "por zona" if a1["dice"] > a0["dice"] else "único"
        else:
            win = "por zona" if a1["cal_components"] < a0["cal_components"] else "único"
        win_zones = zones if win == "por zona" else None
        for name, r in res.items():
            rows.append({"metodo": "A", "mapa": m, "limiar": name, "histerese_p_baixo": np.nan, "k": np.nan,
                         **{k: r[k] for k in METRICS + [c for c in r if c.startswith("dice_")]},
                         "etapa": "limiar", "escolhido_na_etapa": name == win})

        # Histerese sobre o limiar vencedor
        high, high_vals = calibrate_threshold(cal_maps(m), ds.roi, q, win_zones)
        best = {"p": None, **res[win]}
        hyst = []
        for p in sc["hysteresis_low_percentiles"]:
            low, low_vals = calibrate_threshold(cal_maps(m), ds.roi, p, win_zones)
            masks = {s: hysteresis(maps[m][s], high, low, ds.roi) for s in cal_ids + dev_ids}
            r = evaluate_masks(ds, masks)
            hyst.append((p, r, low_vals))
        cands = [h for h in hyst if h[1]["dice"] > res[win]["dice"] + tie]
        if cands:
            top = max(h[1]["dice"] for h in cands)
            p, r, low_vals = max((h for h in cands if h[1]["dice"] >= top - tie), key=lambda h: h[0])  # empate: p mais alto
            best = {"p": p, **r}
        else:
            low_vals = None
        for p, r, _ in hyst:
            rows.append({"metodo": "A", "mapa": m, "limiar": win, "histerese_p_baixo": p, "k": np.nan,
                         **{k: r[k] for k in METRICS + [c for c in r if c.startswith("dice_")]},
                         "etapa": "histerese", "escolhido_na_etapa": best["p"] == p})
        chosen_a[m] = {"limiar": win, "zones": win_zones, "p_low": best["p"]}
        names = zone_names if win_zones is not None else ["ROI inteira"]
        for i, n in enumerate(names):
            thr_rows.append({"mapa": m, "limiar": win, "zona": n, "alto": high_vals[i],
                             "baixo": low_vals[i] if low_vals else np.nan,
                             "p_alto": q, "p_baixo": best["p"] if best["p"] else np.nan})

    # --- Método B -----------------------------------------------------------------------
    kc = sc["kmeans"]
    rnorm = radial_distance(ds.roi.shape, ds.target, ds.radius)
    feats = {}
    for _, row in tqdm(ds.part.iterrows(), total=len(ds.part), desc="Lab"):
        rgb, _ = load_sample(row, size=cfg["image"]["size"])
        rgb = cv2.GaussianBlur(rgb, (0, 0), cfg["pipeline"]["denoise"]["sigma"])
        dx, dy = ds.shift[row.sample_id]
        rgb = translate(rgb, dx, dy)
        lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
        feats[row.sample_id] = pixel_features(lab, rnorm, ds.roi, kc["local_std_px"])
    pooled = np.vstack([feats[s] for s in ref_ids])
    mu, sd = pooled.mean(0), pooled.std(0)
    feats = {s: (f - mu) / sd for s, f in feats.items()}

    def run_k(k, ids):
        out = {}
        for s in tqdm(ids, desc=f"K-means k={k}", leave=False):
            out[s] = kmeans_centers(feats[s], k, seed, kc["n_init"], kc["fit_stride"])
        return out

    b_res = {}
    for k in kc["k"]:
        km = run_k(k, ref_ids + cal_ids + dev_ids)
        ref_centers = np.vstack([km[s][0] for s in ref_ids])
        tau = float(np.percentile(np.concatenate([center_distance(km[s][0], ref_centers) for s in cal_ids]), q))
        masks = {s: clusters_to_mask(km[s][1], center_distance(km[s][0], ref_centers) > tau, ds.roi) for s in cal_ids + dev_ids}
        b_res[k] = (evaluate_masks(ds, masks), tau, ref_centers)
    top = max(r[0]["dice"] for r in b_res.values())
    k_best = min(k for k, r in b_res.items() if r[0]["dice"] >= top - tie)
    for k, (r, tau, _) in b_res.items():
        rows.append({"metodo": "B", "mapa": "K-means", "limiar": f"distância > {tau:.3f}", "histerese_p_baixo": np.nan,
                     "k": k, **{c: r[c] for c in METRICS + [c for c in r if c.startswith("dice_")]},
                     "etapa": "k", "escolhido_na_etapa": k == k_best})
    var = pd.DataFrame(rows)
    var.to_csv(out_dir / "variantes_desenvolvimento.csv", index=False, float_format="%.4f", lineterminator="\n")
    pd.DataFrame(thr_rows).to_csv(out_dir / "limiares.csv", index=False, float_format="%.4f", lineterminator="\n")

    # --- Escolhas aplicadas a desenvolvimento e avaliação ---------------------------------
    final = {}
    for m, ch in chosen_a.items():
        high, _ = calibrate_threshold(cal_maps(m), ds.roi, q, ch["zones"])
        low = calibrate_threshold(cal_maps(m), ds.roi, ch["p_low"], ch["zones"])[0] if ch["p_low"] else high
        final[f"A_{m}"] = {s: hysteresis(maps[m][s], high, low, ds.roi) for s in dev_ids + eval_ids}
    _, tau, ref_centers = b_res[k_best]
    km = run_k(k_best, dev_ids + eval_ids)
    final["B_kmeans"] = {s: clusters_to_mask(km[s][1], center_distance(km[s][0], ref_centers) > tau, ds.roi)
                         for s in dev_ids + eval_ids}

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
        s = metrics.summarize(g, by="grupo").reset_index()
        s.insert(0, "role", role)
        s.insert(0, "variante", v)
        summ.append(s)
        d = g[g.defect_type != "good"]
        t = metrics.summarize(d.assign(grupo="defeituosas"), by="grupo").reset_index()
        t.insert(0, "role", role)
        t.insert(0, "variante", v)
        summ.append(t)
    summary = pd.concat(summ, ignore_index=True)
    summary.to_csv(out_dir / "resumo.csv", index=False, float_format="%.4f", lineterminator="\n")

    # Figura: as 9 de desenvolvimento, GT e as três máscaras finais
    fig = viz.panel_grid(
        [[imgs[s], ds.aligned_gt(s), final["A_intensidade"][s], final["A_maximo"][s], final["B_kmeans"][s]] for s in dev_ids],
        [s.split("/", 1)[1] for s in dev_ids],
        ["imagem alinhada", "GT", "A · intensidade", "A · máximo", f"B · K-means (k={k_best})"],
        cmaps=["gray"] * 5, vmax=[255, 1, 1, 1, 1],
    )
    fig.savefig(out_dir / "exemplos_desenvolvimento.png", dpi=100)

    # Resumo no terminal
    pd.set_option("display.width", 200)
    f = lambda v: f"{v:.3f}"
    cols = ["metodo", "mapa", "limiar", "histerese_p_baixo", "k", "dice", "iou", "precision", "recall",
            "dice_broken_large", "dice_broken_small", "dice_contamination", "cal_components", "escolhido_na_etapa"]
    print("\n1) Variantes no DESENVOLVIMENTO (decisões)")
    print(var[cols].to_string(index=False, float_format=f))
    for m, ch in chosen_a.items():
        print(f"   A · {m}: limiar {ch['limiar']}, histerese {'p_baixo = ' + str(ch['p_low']) if ch['p_low'] else 'não adotada'}")
    print(f"   B · K-means: k = {k_best}")
    print("\n2) Limiares escolhidos")
    print(pd.DataFrame(thr_rows).to_string(index=False, float_format=f))
    c2 = ["variante", "grupo", "n", "dice_mean", "iou_mean", "precision_mean", "recall_mean", "dice_agg", "fp_frac_mean",
          "n_pred_components_mean", "empty_pred"]
    for role, title in (("development", "DESENVOLVIMENTO"), ("evaluation", "AVALIAÇÃO (registro, escolhas já feitas)")):
        print(f"\n3) {title}")
        print(summary.loc[summary.role == role, c2].to_string(index=False, float_format=f))
    print(f"\nSaídas em {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
