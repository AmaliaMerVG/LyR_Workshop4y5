import math
import random
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from generate_similarity_dataset import _load_flights, get_k_shingles

# --- MinHash calculado EN EL MAP, no leído del JSON ---
P_PRIME = 2**31 - 1
N_HASH = 100

# Familia de hash determinística para MinHash (misma idea que el generador)
# Se genera una sola vez, igual para todos los workers
_rng_hash = random.Random(42)
HASH_PARAMS = [( _rng_hash.randint(1, P_PRIME - 1), _rng_hash.randint(0, P_PRIME - 1)) for _ in range(N_HASH)]

def _hash_shingle(shingle):
    """Mismo hash de shingle que usa el generador: polinomial base 31."""
    h_val = 0
    for tok in shingle:
        for ch in tok:
            h_val = (h_val * 31 + ord(ch)) % P_PRIME
    return h_val

def _compute_minhash(shingles, n=100):
    """Calcula la firma MinHash desde el set de shingles."""
    sig = []
    # Pre-calcular hash de cada shingle una sola vez
    hashed = [_hash_shingle(sh) for sh in shingles]
    for a, b in HASH_PARAMS[:n]:
        min_val = P_PRIME
        for hv in hashed:
            mh = ((a * hv + b) % P_PRIME) % 100003
            if mh < min_val:
                min_val = mh
        sig.append(int(min_val if min_val < P_PRIME else 0))
    return sig

def _map_minhash_bands(args):
    """
    MAP (Task 4 - S25):
    Input: (idx, status_sequence)
    1. get_k_shingles(status_sequence, k=5)
    2. _compute_minhash(shingles, n=100)  <- AQUÍ se calcula MinHash
    3. Banding b=20, r=5 -> emite ((b, band_sig), idx)
    """
    chunk, b_bands, r_rows = args
    emitted = []
    for idx, seq in chunk:
        shingles = get_k_shingles(seq, k=5)
        sig = _compute_minhash(shingles, n=100)
        for b in range(b_bands):
            band_sig = tuple(sig[b * r_rows : (b + 1) * r_rows])
            emitted.append(((b, band_sig), idx))
    return emitted

def workshop5_task4():
    print("================================================================")
    print("=== W5 TASK 4: S25 MINHASH (n=100) + BANDING EN MAPREDUCE     ===")
    print("================================================================")
    flights = _load_flights()
    n_f = len(flights)

    # b=20, r=5 (b*r=100): umbral ~ (1/20)^(1/5) ≈ 0.549, FNR en s=0.8 = (1-0.8^5)^20 ≈ 0.000356 = 0.0356%
    b_bands = 20
    r_rows = 5
    fnr_s08 = (1.0 - (0.8 ** r_rows)) ** b_bands

    # Ground truth Jaccard sobre muestra para validar precision/recall
    rng = random.Random(42)
    sample_idx = rng.sample(range(n_f), min(120, n_f))
    shingle_map = {idx: get_k_shingles(flights[idx]["status_sequence"], k=5) for idx in sample_idx}

    true_pos = set()
    all_pairs_sample = []
    for a_i in range(len(sample_idx)):
        for b_i in range(a_i + 1, len(sample_idx)):
            u_i, v_i = sample_idx[a_i], sample_idx[b_i]
            all_pairs_sample.append((min(u_i, v_i), max(u_i, v_i)))
            un = len(shingle_map[u_i] | shingle_map[v_i])
            jacc = (len(shingle_map[u_i] & shingle_map[v_i]) / un) if un else 0.0
            if jacc >= 0.6:
                true_pos.add((min(u_i, v_i), max(u_i, v_i)))

    # MapReduce en paralelo (>= 2 workers)
    # AHORA el Map recibe la secuencia, NO la firma pre-calculada
    indexed_seqs = [(i, flights[i]["status_sequence"]) for i in range(n_f)]
    chunks = [indexed_seqs[i::2] for i in range(2)]
    with ProcessPoolExecutor(max_workers=2) as ex:
        mapped = list(ex.map(_map_minhash_bands, [(c, b_bands, r_rows) for c in chunks]))

    # Reduce: agrupar por (banda, firma_banda) y generar pares candidatos
    grouped = {}
    for part in mapped:
        for key, item_idx in part:
            grouped.setdefault(key, []).append(item_idx)

    candidates = set()
    for _, items in grouped.items():
        if len(items) > 1:
            items_sorted = sorted(set(items))
            for i in range(len(items_sorted)):
                for j in range(i + 1, len(items_sorted)):
                    candidates.add((items_sorted[i], items_sorted[j]))

    sample_set = set(all_pairs_sample)
    pred_pos_sample = candidates & sample_set
    tp = len(pred_pos_sample & true_pos)
    fp = len(pred_pos_sample - true_pos)
    fn = len(true_pos - pred_pos_sample)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0

    total_pairs_n = n_f * (n_f - 1) // 2
    cand_ratio = len(candidates) / max(1, total_pairs_n)
    extrap_cands_500k = int(round(cand_ratio * 500_000))

    print(f"[INFO] Parámetros: b={b_bands}, r={r_rows} (n=100) | FNR teórico en s=0.8: {fnr_s08*100:.4f}% (<= 1%)")
    print(f"[INFO] Map calcula MinHash desde shingles, NO usa flights[i]['minhash_signature']")
    print(f"[INFO] Pares candidatos en {n_f} vuelos: {len(candidates):,} (Extrapolado a 500k pares: ~{extrap_cands_500k:,})")
    print(f"[INFO] Validación (s >= 0.6) -> Precisión: {precision*100:.2f}% | Recall: {recall*100:.2f}%")
    print("================================================================")

if __name__ == "__main__":
    workshop5_task4()