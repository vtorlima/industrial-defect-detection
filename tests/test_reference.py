"""Alinhamento, modelo de referência e Otsu manual."""

import cv2
import numpy as np
import pytest

from pdi_defeitos import reference
from pdi_defeitos.reference import (ReferenceModel, align_to, center_at_size, circular_roi, find_center, otsu_threshold,
                                    radial_gradient_profile, ring_radii, translate, zone_edges, zone_map)
from pdi_defeitos.stats import object_disk


def _bottle(center=(64, 64), size=128):
    img = np.full((size, size), 255, np.uint8)
    cv2.circle(img, center, 40, 60, -1)
    cv2.circle(img, center, 25, 120, 3)  # um "anel"
    return img


def test_translate_integer_shift_and_mask_stays_binary():
    m = np.zeros((20, 20), np.uint8)
    m[5, 5] = 1
    out = translate(m, 3, 2, is_mask=True)
    assert out[7, 8] == 1 and out.sum() == 1
    assert set(np.unique(translate(m, 0.4, 0.6, is_mask=True))) <= {0, 1}


def test_align_to_moves_center_to_target():
    img = _bottle(center=(60, 67))
    aligned, _, (dx, dy) = align_to(img, (64.0, 64.0))
    cx, cy, _ = object_disk(aligned)
    assert (cx, cy) == (pytest.approx(64, abs=0.3), pytest.approx(64, abs=0.3))
    assert (dx, dy) == (pytest.approx(4, abs=0.3), pytest.approx(-3, abs=0.3))


def test_anomaly_map_formula_and_roi():
    rng = np.random.default_rng(0)
    stack = 100 + rng.normal(0, 3, (50, 32, 32))
    model = ReferenceModel.fit(stack, center=(16, 16), radius=10, roi_frac=1.0, eps=2.0)
    img = model.mean.copy()
    img[16, 16] += 50
    z = model.anomaly_map(img)
    assert z[16, 16] == pytest.approx(50 / (model.std[16, 16] + 2))
    assert z[0, 0] == 0  # fora da ROI
    assert model.roi.sum() == circular_roi((32, 32), (16, 16), 10).sum()


def test_otsu_matches_opencv_on_uint8():
    rng = np.random.default_rng(1)
    img = np.concatenate([rng.normal(60, 10, 3000), rng.normal(170, 15, 2000)]).clip(0, 255).astype(np.uint8)
    t_cv, _ = cv2.threshold(img.reshape(50, 100), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert otsu_threshold(img, bins=256, value_range=(0, 256)) == t_cv + 1


def test_otsu_on_real_values_separates_modes():
    rng = np.random.default_rng(2)
    v = np.concatenate([rng.normal(1, 0.2, 5000), rng.normal(6, 0.5, 500)])
    t = otsu_threshold(v)
    assert abs(int((v >= t).sum()) - 500) <= 5  # separa os dois modos (500 valores altos)


HOUGH = dict(sigma=2.0, dp=1, param1=60, param2=30, radius_lo=0.97, radius_hi=1.03)


def test_find_center_finds_the_silhouette():
    cx, cy, r, method = find_center(_bottle(center=(70, 60)), **HOUGH)
    assert method == "hough"
    assert (cx, cy) == (pytest.approx(70, abs=1), pytest.approx(60, abs=1))
    assert r == pytest.approx(40, abs=2)


def test_find_center_is_not_pulled_by_a_blob_on_the_edge():
    """Uma mancha escura colada na borda desloca o centroide do Otsu, não o círculo."""
    img = _bottle()
    cv2.circle(img, (104, 64), 12, 60, -1)
    ox, _, _ = object_disk(img)
    cx, _, _, method = find_center(img, **HOUGH)
    assert method == "hough"
    assert abs(ox - 64) > 1.5 and abs(cx - 64) < 1


def test_find_center_falls_back_to_otsu(monkeypatch):
    monkeypatch.setattr(reference.cv2, "HoughCircles", lambda *a, **k: None)
    img = _bottle(center=(70, 60))
    cx, cy, r, method = find_center(img, **HOUGH)
    assert method == "otsu_fallback"
    assert (cx, cy, r) == object_disk(img)


def _ringed_mean(size=161):
    """Garrafa média sintética: fundo liso, duas famílias de anéis e um trecho calmo entre elas."""
    c = size // 2
    rr = np.hypot(*np.mgrid[:size, :size] - c)
    img = np.full((size, size), 40.0)
    for r0 in (30, 38, 58, 64):           # família 1: 30 e 38; família 2: 58 e 64
        img += 60 * np.exp(-((rr - r0) ** 2) / 4)
    return img, (float(c), float(c))


def test_ring_radii_and_zone_edges_on_synthetic_mean():
    img, center = _ringed_mean()
    prof = radial_gradient_profile(img, center, 75)
    radii = ring_radii(prof, quiet=5)
    for r0 in (30, 38, 58, 64):           # cada anel dá dois picos de gradiente, um de cada lado
        assert any(r0 - 3 < r < r0 for r in radii) and any(r0 < r < r0 + 3 for r in radii)
    edges = zone_edges(prof, quiet=5, min_px=3, r_max=70)
    assert len(edges) == 2
    assert 18 < edges[0] < 28 and 42 < edges[1] < 55   # antes da 1ª família; entre as duas


def test_zone_edges_ignore_short_calm_and_beyond_roi():
    prof = np.array([0, 0, 0, 0, 9, 9, 0, 9, 9, 0, 0, 0, 9, 9, 0, 0, 0, 0], float)
    assert zone_edges(prof, quiet=5, min_px=3, r_max=18) == [4.0, 9.5, 14.5]
    assert zone_edges(prof, quiet=5, min_px=3, r_max=12) == [4.0, 9.5]


def test_zone_map_labels_by_radius():
    z = zone_map((21, 21), (10.0, 10.0), [3.5, 7.5])
    assert z[10, 10] == 0 and z[10, 15] == 1 and z[10, 20] == 2 and z[0, 0] == 2


def _soft_disk(size, center, radius, scale=8):
    """Disco escuro em fundo branco com borda suave (supersampling): centro em fração de pixel."""
    big = np.full((size * scale, size * scale), 255, np.uint8)
    cv2.circle(big, (round((center[0] + 0.5) * scale - 0.5), round((center[1] + 0.5) * scale - 0.5)),
               round(radius * scale), 40, -1)
    return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)


def test_refined_hough_reaches_subpixel_accuracy():
    img = _soft_disk(256, (127.3, 126.6), 100)
    params = dict(sigma=2.0, dp=1, param1=60, param2=30, radius_lo=0.97, radius_hi=1.03)
    hx, hy, _, m0 = find_center(img, **params)
    cx, cy, r, m1 = find_center(img, **params, refine_band=4)
    assert (m0, m1) == ("hough", "hough_ajustado")
    assert np.hypot(cx - 127.3, cy - 126.6) < 0.15
    assert np.hypot(cx - 127.3, cy - 126.6) <= np.hypot(hx - 127.3, hy - 126.6)
    assert r == pytest.approx(100, abs=0.5)


def test_center_at_size_converts_like_resize():
    full = _soft_disk(512, (255.5 + 20, 255.5 - 10), 200)        # centro de pixel em 512 px
    cx, cy, r, method = center_at_size(full, 128, dict(sigma=4.0, dp=1, param1=60, param2=30, radius_lo=0.97,
                                                         radius_hi=1.03, refine_band=6))
    assert method == "hough_ajustado"
    assert (cx, cy) == (pytest.approx(63.5 + 5, abs=0.1), pytest.approx(63.5 - 2.5, abs=0.1))
    assert r == pytest.approx(50, abs=0.3)


def test_leave_one_out_equals_refit_without_image():
    rng = np.random.default_rng(0)
    stack = rng.normal(100, 10, size=(6, 8, 8))
    full = ReferenceModel.fit(stack, (4, 4), 3, 1.0, 2.0)
    loo = full.leave_one_out(stack, 2)
    ref = ReferenceModel.fit(np.delete(stack, 2, axis=0), (4, 4), 3, 1.0, 2.0)
    np.testing.assert_allclose(loo.mean, ref.mean)
    np.testing.assert_allclose(loo.std, ref.std, atol=1e-9)
