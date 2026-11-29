import json
import math
import random
import pandas as pd

STATUS_TOKENS = ["checked_in", "loaded", "transferred", "delivered", "lost"]
NON_LOST_STATUSES = ["checked_in", "loaded", "transferred", "delivered"]
AIRPORTS = ["BOG", "MDE", "CTG", "CLO", "BAQ", "MIA", "JFK", "LAX", "ATL", "MAD"]
AIRLINES = ["AV", "LA", "CM", "AA", "DL", "IB"]


def get_k_shingles(tokens: list[str], k: int = 5) -> set[tuple[str, ...]]:
    if len(tokens) < k:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def lcs_similarity(seq_a: list[str], seq_b: list[str]) -> float:
    """Similitud normalizada basada en Longest Common Subsequence (LCS)."""
    if not seq_a or not seq_b:
        return 0.0
    # Limitar longitud para rapidez en comparaciones masivas
    a = seq_a[:80]
    b = seq_b[:80]
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        ai = a[i - 1]
        for j in range(1, n + 1):
            temp = dp[j]
            if ai == b[j - 1]:
                dp[j] = prev + 1
            else:
                if dp[j - 1] > dp[j]:
                    dp[j] = dp[j - 1]
            prev = temp
    lcs_len = dp[n]
    return round(lcs_len / max(m, n), 4)


def _generate_flight_sequence(rng: random.Random, template_id: int | None):
    if template_id == 0:
        # Plantilla A: congestión / re-escaneos frecuentes en transferencia
        base_cycle = ["checked_in", "loaded", "transferred", "transferred", "delivered"]
        n_bags = rng.randint(18, 28)
    elif template_id == 1:
        # Plantilla B: flujo directo rápido con alta carga
        base_cycle = ["checked_in", "loaded", "delivered", "delivered"]
        n_bags = rng.randint(16, 26)
    else:
        base_cycle = ["checked_in", "loaded", "transferred", "delivered"]
        n_bags = rng.randint(14, 24)

    seq = []
    weights = []
    priorities = []
    lost_count = 0

    for _ in range(n_bags):
        if template_id == 0 and rng.random() < 0.35:
            # Re-escaneo extra en transferencia
            bag_seq = ["checked_in", "transferred", "transferred", "loaded", "delivered"]
        else:
            bag_seq = list(base_cycle)
            if rng.random() < 0.15:
                idx_mut = rng.randrange(len(bag_seq))
                bag_seq[idx_mut] = rng.choice(NON_LOST_STATUSES)

        if rng.random() < 0.025:
            bag_seq.append("lost")
            lost_count += 1

        seq.extend(bag_seq)
        weights.append(round(rng.uniform(6.0, 31.0), 2))
        priorities.append(1.0 if rng.random() < 0.15 else 0.0)

    return seq, float(sum(weights) / len(weights)), float(sum(priorities) / len(priorities)), float(lost_count / len(seq))


def generate_similarity_dataset(n_flights: int = 1050, n_minhash: int = 100, seed: int = 42):
    print("================================================================")
    print("=== WORKSHOP 5: GENERADOR DE DATASET DE SIMILITUD (VUELOS)   ===")
    print("================================================================")
    rng = random.Random(seed)
    p_prime = 2**31 - 1
    hash_params = [(rng.randint(1, p_prime - 1), rng.randint(0, p_prime - 1)) for _ in range(n_minhash)]

    raw_flights = []
    for idx in range(n_flights):
        flight_no = f"{rng.choice(AIRLINES)}{100 + idx:03d}"
        if idx < 180:
            tpl = 0
        elif idx < 360:
            tpl = 1
        else:
            tpl = None

        seq, avg_w, prio_frac, lost_frac = _generate_flight_sequence(rng, tpl)
        shingles = get_k_shingles(seq, k=5)
        minhash_sig = []
        for a, b in hash_params:
            min_val = p_prime
            for sh in shingles:
                h_val = 0
                for tok in sh:
                    for ch in tok:
                        h_val = (h_val * 31 + ord(ch)) % p_prime
                mh = ((a * h_val + b) % p_prime) % 100003
                if mh < min_val:
                    min_val = mh
            minhash_sig.append(int(min_val if min_val < p_prime else 0))

        # Shares por estado (sin lost en occupancy_vector) + avg_weight_kg + priority_frac
        total_tok = len(seq)
        shares = [seq.count(st) / total_tok for st in NON_LOST_STATUSES]
        raw_vec = shares + [avg_w, prio_frac]

        raw_flights.append({
            "flight_no": flight_no,
            "template_cluster": "cluster_rescan_transfer" if tpl == 0 else ("cluster_fast_direct" if tpl == 1 else "standard"),
            "status_sequence": seq,
            "seq_length": len(seq),
            "avg_weight_kg": round(avg_w, 2),
            "priority_frac": round(prio_frac, 4),
            "lost_frac": round(lost_frac, 4),
            "shingle_count": len(shingles),
            "minhash_signature": minhash_sig,
            "_raw_vec": raw_vec,
            "_shingles": shingles,
        })

    # Z-score sobre occupancy_vector (shares sin lost + avg_weight_kg + priority_frac)
    mat = [f["_raw_vec"] for f in raw_flights]
    n_dims = len(mat[0])
    means = [sum(row[d] for row in mat) / len(mat) for d in range(n_dims)]
    stds = []
    for d in range(n_dims):
        var = sum((row[d] - means[d]) ** 2 for row in mat) / len(mat)
        sd = math.sqrt(var)
        stds.append(sd if sd > 1e-9 else 1.0)

    for f in raw_flights:
        rv = f.pop("_raw_vec")
        f["occupancy_vector"] = [round((rv[d] - means[d]) / stds[d], 4) for d in range(n_dims)]

    # Calcular top-5 vecinos por Jaccard exacto
    for i, fi in enumerate(raw_flights):
        si = fi["_shingles"]
        scored = []
        for j, fj in enumerate(raw_flights):
            if i == j:
                continue
            sj = fj["_shingles"]
            union_len = len(si | sj)
            jacc = (len(si & sj) / union_len) if union_len else 0.0
            scored.append((jacc, fj["flight_no"]))
        scored.sort(key=lambda x: x[0], reverse=True)
        fi["neighbors"] = [{"flight_no": fn, "jaccard": round(sc, 4)} for sc, fn in scored[:5]]

    for f in raw_flights:
        f.pop("_shingles", None)

    out_path = "flight_similarity_dataset.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(raw_flights, f, indent=2)

    print(f"[OK] Generados {len(raw_flights):,} vuelos en '{out_path}' (k=5 shingles, n=100 MinHash, z-scored vectors).")



def _load_flights():
    for path in ["flight_similarity_dataset.json", "whorkshop5/flight_similarity_dataset.json"]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            continue
    raise FileNotFoundError("No se encontró 'flight_similarity_dataset.json'. Ejecuta 'generate_similarity_dataset.py'.")


if __name__ == "__main__":
    generate_similarity_dataset()
