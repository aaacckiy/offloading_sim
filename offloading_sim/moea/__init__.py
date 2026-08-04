"""
Багатокритеріальна оптимізація offloading-задачі (Розділ 3-4 статті, Етап 3-4
плану практичної частини).

objectives.py — F1, F2, F3, CV(X) для ПОВНОЇ матриці призначень X (батч-режим,
на відміну від послідовних евристик Етапу 2 з algorithms/).

problem.py     — обгортка pymoo.core.problem.ElementwiseProblem над
objectives.py + фабрика "стандартного" NSGA-III (γ=0.5, без C_cold у F1) —
точка порівняння для NSGA-III-CA (Етап 4).
"""
