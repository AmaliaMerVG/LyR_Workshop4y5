import json
import pandas as pd
import numpy as np


def compute_s11_natural_join(edges: list[dict], nodes: list[dict]) -> pd.DataFrame:
    """S11 Natural Join: une R(from, to, count) con S(node, out_count) y emite p(i, j)."""
    map_r = {}
    for r in edges:
        k = r["from_airport"]
        map_r.setdefault(k, []).append(("R", r["to_airport"], int(r["bag_count"])))

    map_s = {}
    for s in nodes:
        k = s["airport_id"]
        map_s.setdefault(k, []).append(("S", int(s["out_bag_count"])))

    join_keys = sorted(set(map_r.keys()).union(map_s.keys()))
    rows = []
    for key in join_keys:
        s_tuples = map_s.get(key, [])
        r_tuples = map_r.get(key, [])
        if not s_tuples or not r_tuples:
            continue
        out_cnt = s_tuples[0][1]
        for _, to_apt, cnt in r_tuples:
            prob = (cnt / out_cnt) if out_cnt > 0 else 0.0
            rows.append({
                "from_airport": key,
                "to_airport": to_apt,
                "bag_count": cnt,
                "out_bag_count": out_cnt,
                "p_ij": round(prob, 6),
            })
    return pd.DataFrame(rows)


def workshop4_task2():
    print("================================================================")
    print("=== W4 TASK 2: S11 NATURAL JOIN & TRANSITION PROBABILITIES     ===")
    print("================================================================")
    try:
        with open("baggage_graph_dataset.json", "r", encoding="utf-8") as f:
            edges = json.load(f)
        with open("node_summary_dataset.json", "r", encoding="utf-8") as f:
            nodes = json.load(f)
    except FileNotFoundError:
        print("⚠️ ERROR: Ejecuta primero 'generate_mapreduce_data.py' o 'workshop4_task1.py'.")
        return

    df_join = compute_s11_natural_join(edges, nodes)
    airports = sorted(set(df_join["from_airport"]).union(set(df_join["to_airport"])))
    M_join = pd.DataFrame(0.0, index=airports, columns=airports)
    for _, row in df_join.iterrows():
        M_join.loc[row["from_airport"], row["to_airport"]] = row["p_ij"]

    # Validación contra matriz de transición directa desde aristas (Unidad 3)
    M_raw = pd.DataFrame(0.0, index=airports, columns=airports)
    for e in edges:
        M_raw.loc[e["from_airport"], e["to_airport"]] += e["bag_count"]
    row_sums = M_raw.sum(axis=1).replace(0, 1.0)
    M_unit3 = M_raw.div(row_sums, axis=0)

    max_diff = float(np.max(np.abs(M_join.values - M_unit3.values)))
    row_sums_ok = np.allclose(M_join.sum(axis=1).values, 1.0, atol=1e-4)

    print(f"[INFO] Filas producidas por Natural Join (|R| join |S|): {len(df_join)}")
    print(f"[INFO] Diferencia máxima vs matriz M de Unidad 3:        {max_diff:.2e}")
    print(f"[INFO] Filas estocásticas válidas (suman ~1.0):          {row_sums_ok}")
    print("\n[Muestra p(i, j) del Join Natural]:")
    print(df_join.head(10).to_string(index=False))
    print("================================================================")


if __name__ == "__main__":
    workshop4_task2()
