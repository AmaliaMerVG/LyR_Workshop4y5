import json
import hashlib
import pandas as pd


def _partition_key(key_str: str, num_reducers: int) -> int:
    h = int(hashlib.md5(key_str.encode("utf-8")).hexdigest(), 16)
    return h % num_reducers


def simulate_reducer_loads(edges: list[dict], nodes: list[dict], r_values=(1, 2, 4, 8)):
    """Evalúa hot key (ruta más cargada) y carga máxima por reducer para R in {1, 2, 4, 8}."""
    hot_edge = max(edges, key=lambda e: e["bag_count"])
    q_hot = hot_edge["bag_count"]
    hot_key_str = f"{hot_edge['from_airport']}->{hot_edge['to_airport']}"

    # Replicación r en S11 join: cada registro de S se replica hacia los reducers donde caen sus aristas R
    out_to_targets = {}
    for e in edges:
        out_to_targets.setdefault(e["from_airport"], set()).add(f"{e['from_airport']}->{e['to_airport']}")

    rows = []
    for r_tasks in r_values:
        loads = [0] * r_tasks
        for e in edges:
            k = f"{e['from_airport']}->{e['to_airport']}"
            idx = _partition_key(k, r_tasks)
            loads[idx] += e["bag_count"]
        max_load = max(loads)
        avg_load = sum(loads) / r_tasks
        rows.append({
            "R_Reducers": r_tasks,
            "Max_Reducer_Load": max_load,
            "Avg_Reducer_Load": round(avg_load, 1),
            "Skew_Ratio_Max_Avg": round(max_load / avg_load, 2) if avg_load else 0.0,
            "Hot_Key": hot_key_str,
            "q_Hot_Count": q_hot,
        })
    return pd.DataFrame(rows), hot_edge


def workshop4_task4():
    print("================================================================")
    print("=== W4 TASK 4: REDUCER SIZE & REPLICATION RATE (R=1,2,4,8)     ===")
    print("================================================================")
    try:
        with open("baggage_graph_dataset.json", "r", encoding="utf-8") as f:
            edges = json.load(f)
        with open("node_summary_dataset.json", "r", encoding="utf-8") as f:
            nodes = json.load(f)
    except FileNotFoundError:
        print("⚠️ ERROR: Ejecuta primero 'generate_mapreduce_data.py'.")
        return

    df_r, hot = simulate_reducer_loads(edges, nodes, r_values=(1, 2, 4, 8))
    print(f"[INFO] Hot Key (ruta más cargada): {hot['from_airport']} -> {hot['to_airport']} | q = {hot['bag_count']:,} maletas")
    print(f"[INFO] Factor de replicación (r) en Job 1: 1 (agregación directa por par origen-destino)")
    print("\n" + df_r.to_string(index=False))
    print("================================================================")


if __name__ == "__main__":
    workshop4_task4()
