import random
import numpy as np
import pandas as pd
from generate_similarity_dataset import _load_flights, get_k_shingles


def _universal_bucket(shingle_tuple: tuple[str, ...], b_buckets: int, a: int, b: int, p: int) -> int:
    val = 0
    for tok in shingle_tuple:
        for ch in tok:
            val = (val * 31 + ord(ch)) % p
    return ((a * val + b) % p) % b_buckets


def workshop5_task3():
    print("================================================================")
    print("=== W5 TASK 3: S23 HASHED SHINGLES (BUCKETS 2^8, 2^10, 2^12)  ===")
    print("================================================================")
    flights = _load_flights()
    rng = random.Random(42)
    p_prime = 2**31 - 1
    a = rng.randint(1, p_prime - 1)
    b_param = rng.randint(0, p_prime - 1)

    pairs = [rng.sample(range(len(flights)), 2) for _ in range(1000)]
    exact_jacc = []
    shingle_sets = []
    for f in flights:
        shingle_sets.append(get_k_shingles(f["status_sequence"], k=5))
    for i, j in pairs:
        u = len(shingle_sets[i] | shingle_sets[j])
        exact_jacc.append((len(shingle_sets[i] & shingle_sets[j]) / u) if u else 0.0)
    exact_arr = np.array(exact_jacc)

    for exp in [8, 10, 12]:
        B = 2 ** exp
        hashed_sets = [
            {_universal_bucket(sh, B, a, b_param, p_prime) for sh in s_set}
            for s_set in shingle_sets
        ]
        # Matriz característica binaria (B x num_vuelos)
        char_matrix = np.zeros((B, len(flights)), dtype=int)
        for col_idx, h_set in enumerate(hashed_sets):
            for b_idx in h_set:
                char_matrix[b_idx, col_idx] = 1

        est_jacc = []
        for i, j in pairs:
            u = len(hashed_sets[i] | hashed_sets[j])
            est_jacc.append((len(hashed_sets[i] & hashed_sets[j]) / u) if u else 0.0)
        est_arr = np.array(est_jacc)
        mae = float(np.mean(np.abs(est_arr - exact_arr)))
        print(f"  * B = 2^{exp:2d} ({B:4d} cubetas) | Matriz ({B}x{len(flights)}) | Error absoluto medio Jaccard: {mae:.4f}")

    print("================================================================")


if __name__ == "__main__":
    workshop5_task3()
