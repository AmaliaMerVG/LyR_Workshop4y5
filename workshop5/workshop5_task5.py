import random
import numpy as np
import pandas as pd
from generate_similarity_dataset import _load_flights, get_k_shingles, lcs_similarity

def _jaccard_set(a: set, b: set) -> float:
    u = len(a | b)
    return (len(a & b) / u) if u else 0.0

def _cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def _cosine_lsh_signatures(vecs, n=64, seed=123):
    """Task 2: bit = sign(v . x) con n hiperplanos."""
    rng = np.random.RandomState(seed)
    # vecs: (n_f, 6) -> planos: (6, n)
    planes = rng.randn(vecs.shape[1], n)
    dots = vecs @ planes  # (n_f, n)
    return (dots >= 0).astype(np.int8)  # 0/1

def _get_candidates_mh(flights, b_bands=20, r_rows=5):
    buckets = [{} for _ in range(b_bands)]
    for idx, f in enumerate(flights):
        sig = f["minhash_signature"][:100]
        for b in range(b_bands):
            key = tuple(sig[b * r_rows:(b + 1) * r_rows])
            buckets[b].setdefault(key, []).append(idx)
    return buckets

def _get_candidates_cos(cos_sigs, b_bands=16, r_rows=4):
    buckets = [{} for _ in range(b_bands)]
    for idx, sig in enumerate(cos_sigs):
        for b in range(b_bands):
            key = tuple(sig[b * r_rows:(b + 1) * r_rows].tolist())
            buckets[b].setdefault(key, []).append(idx)
    return buckets

def _candidates_from_buckets(buckets, q, b_bands, r_rows, sig_q, is_cos=False):
    cands = set()
    for b in range(b_bands):
        if is_cos:
            key = tuple(sig_q[b * r_rows:(b + 1) * r_rows].tolist())
        else:
            key = tuple(sig_q[b * r_rows:(b + 1) * r_rows])
        for c in buckets[b].get(key, []):
            if c != q:
                cands.add(c)
    return cands

def workshop5_task5():
    print("================================================================")
    print("=== W5 TASK 5: CROSS-METHOD NEIGHBORS & LOST_FRAC OUTCOME TEST ===")
    print("================================================================")
    flights = _load_flights()
    n_f = len(flights)
    rng = random.Random(42)

    shingles_all = [get_k_shingles(f["status_sequence"], k=5) for f in flights]
    vecs_all = np.array([f["occupancy_vector"] for f in flights], dtype=float)

    # --- Candidatos propios por método (CORREGIDO) ---
    # 1) MinHash / Jaccard: b=20, r=5
    mh_buckets = _get_candidates_mh(flights, 20, 5)
    # 2) Cosine LSH: n=64, b=16, r=4
    cos_sigs = _cosine_lsh_signatures(vecs_all, n=64, seed=123)
    cos_buckets = _get_candidates_cos(cos_sigs, 16, 4)

    queries = rng.sample(range(n_f), min(25, n_f))
    overlaps_mh_cos = []
    overlaps_mh_lcs = []
    neighbor_lost_diffs = []
    random_lost_diffs = []
    cand_counts_mh = []
    cand_counts_cos = []
    cand_counts_lcs = []

    for q in queries:
        # --- Cada método con SUS candidatos ---
        sig_mh_q = flights[q]["minhash_signature"][:100]
        cands_mh = _candidates_from_buckets(mh_buckets, q, 20, 5, sig_mh_q, is_cos=False)

        sig_cos_q = cos_sigs[q]
        cands_cos = _candidates_from_buckets(cos_buckets, q, 16, 4, sig_cos_q, is_cos=True)

        # LCS no tiene LSH propio -> candidatos = unión MH + Cos (candidates only, sin fuerza bruta)
        cands_lcs = cands_mh | cands_cos

        # Fallback si un método quedó con <5 candidatos (no mezclar métodos)
        for cands in [cands_mh, cands_cos, cands_lcs]:
            if len(cands) < 5:
                extra = [j for j in rng.sample(range(n_f), 30) if j != q]
                cands.update(extra)

        cand_counts_mh.append(len(cands_mh))
        cand_counts_cos.append(len(cands_cos))
        cand_counts_lcs.append(len(cands_lcs))

        # Top-5 por método, cada uno sobre SU lista
        top5_mh = [j for _, j in sorted([(_jaccard_set(shingles_all[q], shingles_all[c]), c) for c in cands_mh], reverse=True)[:5]]
        top5_cos = [j for _, j in sorted([(_cosine_vec(vecs_all[q], vecs_all[c]), c) for c in cands_cos], reverse=True)[:5]]
        top5_lcs = [j for _, j in sorted([(lcs_similarity(flights[q]["status_sequence"], flights[c]["status_sequence"]), c) for c in cands_lcs], reverse=True)[:5]]

        overlaps_mh_cos.append(len(set(top5_mh) & set(top5_cos)) / 5.0)
        overlaps_mh_lcs.append(len(set(top5_mh) & set(top5_lcs)) / 5.0)

        lq = flights[q]["lost_frac"]
        for nb in top5_mh:
            neighbor_lost_diffs.append(abs(lq - flights[nb]["lost_frac"]))
        for rnd_idx in rng.sample([k for k in range(n_f) if k != q], 5):
            random_lost_diffs.append(abs(lq - flights[rnd_idx]["lost_frac"]))

    print(f"[Parte A] Overlap@5 promedio en {len(queries)} consultas:")
    print(f"  * MinHash Jaccard vs Cosine LSH: {np.mean(overlaps_mh_cos)*100:.2f}%")
    print(f"  * MinHash Jaccard vs LCS Seq:    {np.mean(overlaps_mh_lcs)*100:.2f}%")
    print(f"  * Candidatos promedio examinados -> MH: {np.mean(cand_counts_mh):.1f} | Cos: {np.mean(cand_counts_cos):.1f} | LCS (union): {np.mean(cand_counts_lcs):.1f}")
    print("  * Nota desacuerdos: Jaccard/LCS capturan patrones secuenciales/shingles; Cosine mide proporciones z-score.")
    print("\n[Parte B] Prueba de desenlace (lost_frac, fuera del vector):")
    print(f"  * MAE |lost_frac(vuelo) - lost_frac(5 vecinos)|:  {np.mean(neighbor_lost_diffs):.5f}")
    print(f"  * MAE |lost_frac(vuelo) - lost_frac(5 aleatorios)|:{np.mean(random_lost_diffs):.5f}")
    print("================================================================")

if __name__ == "__main__":
    workshop5_task5()