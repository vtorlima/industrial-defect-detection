"""Segmentação (Fase 5): limiar por zona, histerese e K-means, com dados sintéticos."""

import numpy as np
import pytest

from pdi_defeitos.segment import (calibrate_threshold, center_distance, clean_mask, clusters_to_mask, hysteresis,
                                  kmeans_centers, otsu_by_zone, pixel_features, radial_thickness,
                                  remove_thin_arcs, zone_mean_std_threshold)


def test_calibrate_threshold_single_and_by_zone():
    roi = np.ones((10, 10), np.uint8)
    zones = np.zeros((10, 10), np.int8)
    zones[:, 5:] = 1
    maps = [np.where(zones == 0, 1.0, 5.0) + 0.01 * i for i in range(3)]
    thr, vals = calibrate_threshold(maps, roi, 50)
    assert len(vals) == 1 and np.all(thr == vals[0])
    thr, vals = calibrate_threshold(maps, roi, 50, zones)
    assert vals == [pytest.approx(1.01), pytest.approx(5.01)]
    assert thr[0, 0] == vals[0] and thr[0, 9] == vals[1]


def test_calibrate_threshold_percentile_per_zone():
    roi = np.ones((10, 10), np.uint8)
    zones = np.zeros((10, 10), np.int8)
    zones[:, 5:] = 1
    m = np.tile(np.arange(10.0), (10, 1))           # zona 0: valores 0 a 4; zona 1: 5 a 9
    _, vals = calibrate_threshold([m], roi, [0, 100], zones)
    assert vals == [0.0, 9.0]                        # mínimo na zona 0, máximo na zona 1
    _, same = calibrate_threshold([m], roi, [50, 50], zones)
    assert same == calibrate_threshold([m], roi, 50, zones)[1]
    with pytest.raises(ValueError):
        calibrate_threshold([m], roi, [50, 50, 50], zones)


def test_calibrate_threshold_ignores_outside_roi():
    roi = np.zeros((10, 10), np.uint8)
    roi[2:8, 2:8] = 1
    m = np.ones((10, 10))
    m[0, 0] = 1e6
    _, vals = calibrate_threshold([m], roi, 100)
    assert vals == [1.0]


def test_hysteresis_keeps_only_regions_with_a_seed():
    z = np.zeros((20, 20))
    z[2:6, 2:10] = 2.0        # região média com uma semente
    z[3, 4] = 5.0
    z[12:16, 12:16] = 2.0     # região média sem semente: some
    roi = np.ones_like(z, np.uint8)
    m = hysteresis(z, high=4.0, low=1.5, roi=roi)
    assert m[2:6, 2:10].all() and not m[12:16, 12:16].any()
    assert np.array_equal(hysteresis(z, 4.0, 4.0, roi), (z >= 4.0).astype(np.uint8))  # low = high


def test_hysteresis_accepts_threshold_maps_and_respects_roi():
    z = np.full((10, 10), 2.0)
    roi = np.ones_like(z, np.uint8)
    roi[:, 8:] = 0
    high = np.full_like(z, 3.0)
    high[5, 5] = 1.0          # semente só onde o limiar alto é menor
    m = hysteresis(z, high, 1.5, roi)
    assert m[:, :8].all() and not m[:, 8:].any()


def test_pixel_features_shape_and_local_std():
    lab = np.zeros((20, 20, 3))
    lab[..., 0] = 50
    lab[10, 10, 0] = 200      # um ponto que muda a textura em volta
    rnorm = np.zeros((20, 20))
    roi = np.ones((20, 20), np.uint8)
    f = pixel_features(lab, rnorm, roi, std_px=5)
    assert f.shape == (400, 5)
    std = f[:, 3].reshape(20, 20)
    assert std[0, 0] == pytest.approx(0.0) and std[10, 10] > 10


def test_kmeans_finds_a_distinct_group_far_from_reference_centers():
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 0.1, (900, 2))
    odd = rng.normal(5, 0.1, (100, 2))
    feats = np.vstack([normal, odd])
    centers, labels = kmeans_centers(feats, k=2, seed=0, n_init=2, fit_stride=1)
    ref_centers, _ = kmeans_centers(rng.normal(0, 0.1, (500, 2)), k=2, seed=0, n_init=2, fit_stride=1)
    d = center_distance(centers, ref_centers)
    defect = d > 1.0
    assert defect.sum() == 1
    roi = np.ones((1000, 1), np.uint8)
    mask = clusters_to_mask(labels, defect, roi)
    assert mask[900:].all() and not mask[:900].any()


def test_zone_mean_std_threshold_uses_each_zone():
    roi = np.ones((10, 10), np.uint8)
    zones = np.zeros((10, 10), np.int8)
    zones[:, 5:] = 1
    rng = np.random.default_rng(0)
    maps = [np.where(zones == 0, rng.normal(1, 0.1, (10, 10)), rng.normal(5, 1.0, (10, 10))) for _ in range(50)]
    thr, vals, means, stds = zone_mean_std_threshold(maps, roi, zones, k=3)
    assert means == [pytest.approx(1, abs=0.02), pytest.approx(5, abs=0.1)]
    assert stds == [pytest.approx(0.1, abs=0.01), pytest.approx(1.0, abs=0.05)]
    assert vals[0] == pytest.approx(means[0] + 3 * stds[0]) and thr[0, 9] == vals[1]


def test_otsu_by_zone_finds_the_bright_spot_in_each_zone():
    d = np.zeros((20, 20))
    zones = np.zeros((20, 20), np.int8)
    zones[:, 10:] = 1
    d[:, 10:] = 3.0                   # zona 1 mais alta, mas uniforme
    d[2:5, 2:5] = 10.0                # mancha na zona 0
    d[12:15, 12:15] = 20.0            # mancha na zona 1
    m = otsu_by_zone(d, np.ones_like(d, np.uint8), zones)
    assert m[2:5, 2:5].all() and m[12:15, 12:15].all() and m.sum() == 18


def test_clean_mask_operations():
    roi = np.ones((40, 40), np.uint8)
    m = np.zeros((40, 40), np.uint8)
    m[5:15, 5:15] = 1                 # defeito compacto 10x10
    m[25, 2:38] = 1                   # arco fino de 1 px (falso positivo típico)
    m[30:32, 30:32] = 1               # ponto pequeno, 4 px
    m[8:12, 9] = 0                    # fenda de 1 px dentro do defeito
    opened = clean_mask(m, roi, open_r=1)
    assert opened[25].sum() == 0 and opened[6:14, 11:14].all()         # some o arco, fica o defeito (longe da fenda)
    closed = clean_mask(m, roi, close_r=1)
    assert closed[8:12, 9].all()                                        # o fechamento tapa a fenda
    removed = clean_mask(m, roi, min_area=10)
    assert removed[30:32, 30:32].sum() == 0 and removed[5:15, 5:15].sum() > 90
    assert np.array_equal(clean_mask(m, roi), m)                        # tudo desligado: nada muda


def test_clean_mask_respects_roi():
    roi = np.zeros((20, 20), np.uint8)
    roi[:, :10] = 1
    m = np.ones((20, 20), np.uint8)
    assert clean_mask(m, roi, close_r=2)[:, 10:].sum() == 0


def _ring_and_blob():
    """Máscara 101×101 com centro (50, 50): um arco fino no raio 40 e uma mancha grossa."""
    yy, xx = np.mgrid[:101, :101]
    r, ang = np.hypot(xx - 50, yy - 50), np.degrees(np.arctan2(yy - 50, xx - 50))
    arc = (np.abs(r - 40) <= 1.5) & (ang > 0) & (ang < 90)          # ~3 px de espessura
    blob = np.hypot(xx - 30, yy - 50) <= 9                            # 18 px de diâmetro
    return arc, blob


def test_radial_thickness_arc_vs_blob():
    arc, blob = _ring_and_blob()
    assert radial_thickness(arc, (50, 50), (10, 90)) < 3
    assert radial_thickness(blob, (50, 50), (10, 90)) > 10
    assert radial_thickness(np.zeros_like(arc), (50, 50), (10, 90)) == 0.0


def test_remove_thin_arcs_keeps_thick_components():
    arc, blob = _ring_and_blob()
    out, thick = remove_thin_arcs((arc | blob).astype(np.uint8), (50, 50), max_thickness=6)
    assert len(thick) == 2
    assert out[blob].all() and not out[arc].any()
    same, _ = remove_thin_arcs((arc | blob).astype(np.uint8), (50, 50), max_thickness=0)
    assert same.sum() == (arc | blob).sum()                           # 0 desliga o filtro
