# -*- coding: utf-8 -*-
"""Tests de py/models/metrics/metrics.py — las funciones de métrica que sostienen las
conclusiones de la tesis. Son puras (no cargan pesos ni datos), así que un fallo aquí
revelaría un bug que invalidaría resultados, no los cambia."""
import numpy as np
from _helpers import load_module

M = load_module("py/models/metrics/metrics.py", "urbanet_metrics")


def test_clasificacion_perfecta():
    em = M.EvaluationMetrics(task="classifications")
    r = em.calculate(np.array([0, 1, 1, 0]), np.array([0, 1, 1, 0]))
    assert r["accuracy"] == 1.0
    assert r["f1_score"] == 1.0
    assert r["precision"] == 1.0
    assert r["recall"] == 1.0


def test_clasificacion_mitad():
    em = M.EvaluationMetrics(task="classifications")
    r = em.calculate(np.array([0, 1, 0, 1]), np.array([0, 1, 1, 0]))
    assert abs(r["accuracy"] - 0.5) < 1e-9


def test_regresion_perfecta():
    em = M.EvaluationMetrics(task="regression")
    r = em.calculate(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0]))
    assert r["r2_score"] == 1.0
    assert r["mae"] == 0.0
    assert r["rmse"] == 0.0


def test_regresion_error_conocido():
    em = M.EvaluationMetrics(task="regression")
    r = em.calculate(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]))
    assert abs(r["mae"] - 1.0) < 1e-9
    assert abs(r["mse"] - 1.0) < 1e-9


def test_iou_identico():
    heat = np.array([[0.9, 0.1], [0.1, 0.9]])
    seg = np.array([[1, 0], [0, 1]])
    iou, *_ = M.calculate_iou(heat, seg, class_label=1, threshold=0.5)
    assert abs(iou - 1.0) < 1e-9


def test_iou_disjunto():
    heat = np.array([[0.9, 0.0], [0.0, 0.0]])
    seg = np.array([[0, 0], [0, 1]])
    iou, *_ = M.calculate_iou(heat, seg, class_label=1, threshold=0.5)
    assert iou == 0.0


def test_iou_parcial():
    # heatmap marca la fila de arriba; el objeto es la columna izquierda -> 1 interseccion, 3 union
    heat = np.array([[0.9, 0.9], [0.0, 0.0]])
    seg = np.array([[1, 0], [1, 0]])
    iou, *_ = M.calculate_iou(heat, seg, class_label=1, threshold=0.5)
    assert abs(iou - 1 / 3) < 1e-9
