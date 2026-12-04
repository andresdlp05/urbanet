# -*- coding: utf-8 -*-
"""Tests de py/datasets/placepulse.py — mapeo de categorías y geolocalización (puros)."""
from _helpers import load_module

PP = load_module("py/datasets/placepulse.py", "urbanet_placepulse")


def test_map_category():
    p = PP.PlacePulse()
    assert p.map_category("safer") == "safety"
    assert p.map_category("livelier") == "lively"
    assert p.map_category("more boring") == "boring"
    assert p.map_category("wealthier") == "wealthy"
    assert p.map_category("more depressing") == "depressing"
    assert p.map_category("more beautiful") == "beautiful"
    assert p.map_category("algo desconocido") == "none"


def test_localize_rio():
    p = PP.PlacePulse()
    cont, country, city = p.localize_point(-23.0, -43.4)   # dentro de Río de Janeiro
    assert city == "Rio De Janeiro"
    assert country == "Brasil"


def test_localize_fuera():
    p = PP.PlacePulse()
    cont, country, city = p.localize_point(0.0, 0.0)        # golfo de Guinea: ninguna ciudad
    assert city == "Unknown"
