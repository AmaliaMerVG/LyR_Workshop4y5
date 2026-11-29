import math
import random
import numpy as np
import pandas as pd
from generate_similarity_dataset import _load_flights


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _hyperplane_sig(vec: np.ndarray, planes: np.ndarray) -> np.ndarray:
    projs = planes @ vec
    return (projs >= 0).astype(int)


def workshop5_task2():
    print("================================================================")
    print("=== W5 TASK 2: COSINE LSH WITH RANDOM HYPERPLANES              ===")
    print("================================================================")
    flights = _load_flights()
    vecs = np.array([f["occupancy_vector"] for f in flights], dtype=float)
    n_items, dim = vecs.shape
    rng = np.random.default_rng(42)

    # 1. Verificación del ángulo theta y fracción de bits coincidentes en 1,000 pares
    py_rng = random.Random(42)
    pairs_1k = [py_rng.sample(range(n_items), 2) for _ in range(1000)]

    for n_bits in [16, 32, 64, 128]:
        planes = rng.standard_normal((n_bits, dim))
        sigs = np.array([_hyperplane_sig(v, planes) for v in vecs])

        abs_err_deg = []
        for i, j in pairs_1k:
            c_true = _cosine_sim(vecs[i], vecs[j])
            theta_true_deg = math.degrees(math.acos(c_true))
            agree = float(np.mean(sigs[i] == sigs[j]))
            est_cos = math.cos(math.pi * (1.0 - agree))
            theta_est_deg = math.degrees(math.acos(float(np.clip(est_cos, -1.0, 1.0))))
            abs_err_deg.append(abs(theta_est_deg - theta_true_deg))

        print(f"  * n = {n_bits:3d} hiperplanos | Error angular promedio (1,000 pares): {np.mean(abs_err_deg):6.2f}°")

    # 2. Banding sobre n=64 bits (16 bandas x 4 bits) para 50 consultas vs brute-force top-5
    n_bits = 64
    n_bands = 16
    rows_per_band = n_bits // n_bands
    planes = rng.standard_normal((n_bits, dim))
    sigs = np.array([_hyperplane_sig(v, planes) for v in vecs])

    buckets = [{} for _ in range(n_bands)]
    for idx, s in enumerate(sigs):
        for b in range(n_bands):
            band_key = tuple(s[b * rows_per_band : (b + 1) * rows_per_band].tolist())
            buckets[b].setdefault(band_key, []).append(idx)

    queries = py_rng.sample(range(n_items), 50)
    recalls = []
    total_comparisons = 0
    brute_comparisons = 50 * (n_items - 1)

    for q in queries:
        sims = [(j, _cosine_sim(vecs[q], vecs[j])) for j in range(n_items) if j != q]
        sims.sort(key=lambda x: x[1], reverse=True)
        top5_true = {j for j, _ in sims[:5]}

        cands = set()
        for b in range(n_bands):
            b_key = tuple(sigs[q][b * rows_per_band : (b + 1) * rows_per_band].tolist())
            for cand in buckets[b].get(b_key, []):
                if cand != q:
                    cands.add(cand)
        total_comparisons += len(cands)
        cand_scored = [(c, _cosine_sim(vecs[q], vecs[c])) for c in cands]
        cand_scored.sort(key=lambda x: x[1], reverse=True)
        top5_lsh = {c for c, _ in cand_scored[:5]}
        recalls.append(len(top5_true & top5_lsh) / 5.0)

    saved_frac = 1.0 - (total_comparisons / brute_comparisons)
    print(f"\n[Parte B] Banding (b={n_bands}, r={rows_per_band}) en 50 consultas:")
    print(f"  * Recall@5 promedio vs fuerza bruta: {np.mean(recalls)*100:.2f}%")
    print(f"  * Fracción de comparaciones ahorradas: {saved_frac*100:.2f}% ({total_comparisons:,} / {brute_comparisons:,})")
    print("================================================================")


if __name__ == "__main__":
    workshop5_task2()
