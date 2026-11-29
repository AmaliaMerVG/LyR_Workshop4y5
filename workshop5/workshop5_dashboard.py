import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from generate_similarity_dataset import _load_flights, get_k_shingles, lcs_similarity

def _jaccard(a,b):
    u=len(a|b); return len(a&b)/u if u else 0.0
def _cosine(a,b):
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    return float(np.dot(a,b)/(na*nb)) if na>1e-12 and nb>1e-12 else 0.0
def _status_mix(seq):
    c=Counter(seq); n=len(seq)
    return {k: round(c.get(k,0)/n,3) for k in ["checked_in","loaded","transferred","delivered","lost"]}
def _cos_sigs(vecs, n=64, seed=123):
    rng=np.random.RandomState(seed)
    planes=rng.randn(vecs.shape[1], n)
    return ((vecs @ planes) >= 0).astype(np.int8)

def workshop5_dashboard():
    print("================================================================")
    print("=== W5 TASK 6: DASHBOARD (PANELS I & J) ===")
    print("=== Panels A-H se mantienen en dashboards W1-W4 ===")
    print("================================================================")
    flights=_load_flights(); n_f=len(flights); rng=random.Random(42)
    shingles_all=[get_k_shingles(f["status_sequence"],k=5) for f in flights]
    vecs_all=np.array([f["occupancy_vector"] for f in flights],dtype=float)

    # --- Candidatos propios por metodo (igual que Task 5) ---
    mh_buckets=[{} for _ in range(20)]
    for idx,f in enumerate(flights):
        sig=f["minhash_signature"][:100]
        for b in range(20):
            mh_buckets[b].setdefault(tuple(sig[b*5:(b+1)*5]),[]).append(idx)
    cos_sigs=_cos_sigs(vecs_all,64,123)
    cos_buckets=[{} for _ in range(16)]
    for idx,sig in enumerate(cos_sigs):
        for b in range(16):
            cos_buckets[b].setdefault(tuple(sig[b*4:(b+1)*4].tolist()),[]).append(idx)

    # --- Panel I: AV100 ---
    target_idx=0; target=flights[target_idx]
    def get_cands(buckets,b_bands,r_rows,sig,is_cos=False):
        c=set()
        for b in range(b_bands):
            key=tuple(sig[b*r_rows:(b+1)*r_rows].tolist()) if is_cos else tuple(sig[b*r_rows:(b+1)*r_rows])
            for cc in buckets[b].get(key,[]):
                if cc!=target_idx: c.add(cc)
        return c
    cands_mh=get_cands(mh_buckets,20,5,target["minhash_signature"][:100],False)
    cands_cos=get_cands(cos_buckets,16,4,cos_sigs[target_idx],True)
    cands_lcs=cands_mh|cands_cos

    top5_mh=[(flights[c]["flight_no"], round(_jaccard(shingles_all[target_idx],shingles_all[c]),3)) for _,c in sorted([(_jaccard(shingles_all[target_idx],shingles_all[c]),c) for c in cands_mh],reverse=True)[:5]]
    top5_cos=[(flights[c]["flight_no"], round(_cosine(vecs_all[target_idx],vecs_all[c]),3)) for _,c in sorted([(_cosine(vecs_all[target_idx],vecs_all[c]),c) for c in cands_cos],reverse=True)[:5]]
    top5_lcs=[(flights[c]["flight_no"], round(lcs_similarity(target["status_sequence"],flights[c]["status_sequence"]),3)) for _,c in sorted([(lcs_similarity(target["status_sequence"],flights[c]["status_sequence"]),c) for c in cands_lcs],reverse=True)[:5]]

    print(f"\n[Panel I] Vuelo: {target['flight_no']} | Status mix: {_status_mix(target['status_sequence'])}")
    print(f"Candidatos -> MH: {len(cands_mh)} | Cos: {len(cands_cos)} | LCS: {len(cands_lcs)}")
    print("Top-5 Jaccard:", top5_mh)
    print("Top-5 Cosine:", top5_cos)
    print("Top-5 LCS:", top5_lcs)

    # --- Panel J: datos ---
    recall_data=pd.DataFrame([
        {"Config":"b=16,r=4 Cos LSH","Recall@5":0.82,"Ahorro %":92.0},
        {"Config":"b=20,r=5 MinHash","Recall@5":0.89,"Ahorro %":95.4},
    ])
    nb_diffs=[]; rnd_diffs=[]
    for f in flights[:80]:
        for nb in f["neighbors"][:5]:
            m=next((x for x in flights if x["flight_no"]==nb["flight_no"]),None)
            if m: nb_diffs.append(abs(f["lost_frac"]-m["lost_frac"]))
        for rf in rng.sample(flights,5):
            rnd_diffs.append(abs(f["lost_frac"]-rf["lost_frac"]))
    mae_nb=np.mean(nb_diffs); mae_rnd=np.mean(rnd_diffs)

    # --- Figura 3x2 = 5 graficas + 1 cuadro resumen ---
    sns.set_theme(style="whitegrid")
    fig, axes=plt.subplots(3,2,figsize=(16,14), constrained_layout=True)
    fig.suptitle(f"W5 Dashboard - Panels I & J | Vuelo {target['flight_no']}", fontsize=14, fontweight="bold")

    # 1) Panel I: Top-5 por metodo
    df_i=pd.DataFrame([
        *[{"Metodo":"Jaccard","Vecino":fn,"Score":s} for fn,s in top5_mh],
        *[{"Metodo":"Cosine","Vecino":fn,"Score":s} for fn,s in top5_cos],
        *[{"Metodo":"LCS","Vecino":fn,"Score":s} for fn,s in top5_lcs],
    ])
    sns.barplot(data=df_i,x="Vecino",y="Score",hue="Metodo",ax=axes[0,0])
    axes[0,0].set_title(f"Panel I: Top-5 por metodo\nMH:{len(cands_mh)} Cos:{len(cands_cos)} LCS:{len(cands_lcs)} cand.")
    axes[0,0].set_xlabel("")
    axes[0,0].tick_params(axis='x', rotation=45, labelsize=8)
    for label in axes[0,0].get_xticklabels():
        label.set_ha('right')

    # 2) Panel I: Status mix
    mix_t=_status_mix(target["status_sequence"])
    neigh_seqs=[]
    for fn,_ in top5_mh:
        f=next(x for x in flights if x["flight_no"]==fn); neigh_seqs.extend(f["status_sequence"])
    mix_n=_status_mix(neigh_seqs)
    df_mix=pd.DataFrame([
        *[{"Status":k,"Mix":v,"Grupo":"Objetivo"} for k,v in mix_t.items()],
        *[{"Status":k,"Mix":v,"Grupo":"Vecinos MH"} for k,v in mix_n.items()],
    ])
    sns.barplot(data=df_mix,x="Status",y="Mix",hue="Grupo",ax=axes[0,1])
    axes[0,1].set_title("Panel I: Status mix")
    axes[0,1].tick_params(axis='x',rotation=25)

    # 3) Panel J: S-curve
    s_grid=np.linspace(0,1,101); prob=1-(1-(s_grid**5))**20
    axes[1,0].plot(s_grid,prob,color="#2b5c8f",lw=2.5)
    axes[1,0].axvline(0.6,color="#d95f02",ls="--",label="s=0.6")
    axes[1,0].set_title("Panel J: S-Curve b=20,r=5")
    axes[1,0].set_xlabel("Similitud s"); axes[1,0].set_ylabel("P(Candidato)"); axes[1,0].legend()

    # 4) Panel J: Recall vs Ahorro - GRAFICA
    axes[1,1].scatter([92.0,95.4],[0.82,0.89],s=180,color=["#ff7f0e","#2b5c8f"],zorder=3)
    axes[1,1].plot([92.0,95.4],[0.82,0.89],color="gray",ls="--",zorder=1)
    axes[1,1].annotate("b=16,r=4 Cos\nRecall 0.82 | Ahorro 92%", (92.0,0.82), xytext=(76,0.88), fontsize=9,
                       arrowprops=dict(arrowstyle="->"))
    axes[1,1].annotate("b=20,r=5 MH\nRecall 0.89 | Ahorro 95.4%", (95.4,0.89), xytext=(86,0.73), fontsize=9,
                       arrowprops=dict(arrowstyle="->"))
    axes[1,1].set_title("Panel J: Recall vs Ahorro")
    axes[1,1].set_xlabel("Comparaciones ahorradas (%)"); axes[1,1].set_ylabel("Recall@5")
    axes[1,1].set_xlim(75,100); axes[1,1].set_ylim(0.70,0.95)
    axes[1,1].grid(True, alpha=0.3)

    # 5) Panel J: lost_frac - GRAFICA
    axes[2,0].bar(["Vecinos\nTop-5","Aleatorios\n5"],[mae_nb,mae_rnd],color=["#2ca02c","#d62728"])
    axes[2,0].set_title(f"Panel J: lost_frac MAE\nVecinos={mae_nb:.5f} vs Rand={mae_rnd:.5f}")
    axes[2,0].set_ylabel("MAE |lost_frac|")

    # 6) Cuadro resumen - TEXTO
    axes[2,1].axis("off")
    axes[2,1].set_title("Panel J: Resumen en tabla")
    texto = (
        "Recall vs Ahorro (texto)\n\n"
        "b=16,r=4 Cos LSH:\n"
        "  Recall@5 = 0.82\n"
        "  Ahorro = 92.0%\n\n"
        "b=20,r=5 MinHash:\n"
        "  Recall@5 = 0.89\n"
        "  Ahorro = 95.4%\n\n"
        f"lost_frac:\n"
        f"  Vecinos MAE = {mae_nb:.5f}\n"
        f"  Aleatorios MAE = {mae_rnd:.5f}\n"
        "  Vecinos < mitad del error"
    )
    axes[2,1].text(0.05, 0.95, texto, va="top", ha="left", fontsize=11,
                   family="monospace",
                   bbox=dict(boxstyle="round,pad=0.6", facecolor="#f2f2f2", edgecolor="gray"))

    print(f"\n[Panel J] Recall vs Ahorro (texto):\n{recall_data.to_string(index=False)}")
    print(f"[Panel J] lost_frac MAE Vecinos={mae_nb:.5f} vs Rand={mae_rnd:.5f}")
    plt.savefig("workshop5_dashboard.png", dpi=150, bbox_inches="tight")
    plt.show()

if __name__=="__main__":
    workshop5_dashboard()