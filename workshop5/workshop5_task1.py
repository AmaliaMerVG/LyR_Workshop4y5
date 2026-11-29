import json
import math
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from generate_similarity_dataset import get_k_shingles, lcs_similarity


def _load_flights():
    for path in ["flight_similarity_dataset.json", "whorkshop5/flight_similarity_dataset.json"]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            continue
    raise FileNotFoundError("No se encontró 'flight_similarity_dataset.json'. Ejecuta 'generate_similarity_dataset.py'.")


def workshop5_task1():
    print("================================================================")
    print("=== W5 TASK 1: DISTANCE MEASURES & CONCENTRATION (5,000 PAIRS) ===")
    print("================================================================")
    flights = _load_flights()
    rng = random.Random(42)
    n_f = len(flights)

    jacc_list, cos_list, l1_list, l2_list = [], [], [], []
    for _ in range(5000):
        i, j = rng.sample(range(n_f), 2)
        fi, fj = flights[i], flights[j]

        si = get_k_shingles(fi["status_sequence"], k=5)
        sj = get_k_shingles(fj["status_sequence"], k=5)
        union_ab = len(si | sj)
        jacc = (len(si & sj) / union_ab) if union_ab else 0.0

        vi = np.array(fi["occupancy_vector"], dtype=float)
        vj = np.array(fj["occupancy_vector"], dtype=float)
        denom = np.linalg.norm(vi) * np.linalg.norm(vj)
        cos_sim = float(np.dot(vi, vj) / denom) if denom > 1e-12 else 0.0
        l1 = float(np.sum(np.abs(vi - vj)))
        l2 = float(np.linalg.norm(vi - vj))

        jacc_list.append(jacc)
        cos_list.append(cos_sim)
        l1_list.append(l1)
        l2_list.append(l2)

    df_5k = pd.DataFrame({
        "Jaccard": jacc_list,
        "Cosine": cos_list,
        "L1": l1_list,
        "L2": l2_list,
    })

    # Correlación en 500 pares incluyendo LCS de Unidad 5
    j500, c500, lcs500 = [], [], []
    for _ in range(500):
        i, j = rng.sample(range(n_f), 2)
        fi, fj = flights[i], flights[j]
        si = get_k_shingles(fi["status_sequence"], k=5)
        sj = get_k_shingles(fj["status_sequence"], k=5)
        j500.append(len(si & sj) / max(1, len(si | sj)))
        vi = np.array(fi["occupancy_vector"], dtype=float)
        vj = np.array(fj["occupancy_vector"], dtype=float)
        denom = np.linalg.norm(vi) * np.linalg.norm(vj)
        c500.append(float(np.dot(vi, vj) / denom) if denom > 1e-12 else 0.0)
        lcs500.append(lcs_similarity(fi["status_sequence"], fj["status_sequence"]))

    df_500 = pd.DataFrame({"Jaccard": j500, "Cosine": c500, "LCS_Sim": lcs500})
    corr_mat = df_500.corr()

    # Concentración de distancia (relación (max - min) / min o std/mean en L2 y L1)
    l2_arr = np.array(l2_list)
    conc_l2 = (l2_arr.max() - l2_arr.min()) / max(l2_arr.min(), 1e-9)

    print("[Parte A] Resumen estadístico en 5,000 pares aleatorios:")
    print(df_5k.describe().round(4).to_string())
    print(f"[INFO] Índice relativo de concentración L2 ((max-min)/min): {conc_l2:.4f}")
    print("\n[Parte B] Correlación (Jaccard, Cosine, LCS Similarity) en 500 pares:")
    print(corr_mat.round(4).to_string())

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df_5k["Jaccard"], bins=25, ax=axes[0], color="#1f77b4", kde=True)
    axes[0].set_title("Distribución Jaccard (k=5 Shingles, 5,000 pares)")
    sns.histplot(df_5k["L2"], bins=25, ax=axes[1], color="#ff7f0e", kde=True)
    axes[1].set_title("Distribución Distancia L2 (Occupancy Vector, 5,000 pares)")
    plt.tight_layout()
    plt.savefig("workshop5_task1_distances.png", dpi=300)
    print("[INFO] Gráfica guardada en 'workshop5_task1_distances.png'.")
    print("================================================================")


if __name__ == "__main__":
    workshop5_task1()
