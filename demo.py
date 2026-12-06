# Self-contained demo: a tumour-vs-normal discovery cohort and a tumour validation cohort with survival.
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import degs, select_features, core_genes, single_gene_auc, c_index

G, N_TUMOUR_PROG, N_PROGNOSTIC = 1500, 400, 10


def simulate(n_tumour, n_normal, rng, batch_shift=0.0):
    """Tumour vs normal differs in hundreds of genes (a broad tumour programme). Survival among tumours
    depends on a separate 10-gene programme that does NOT differ between tumour and normal tissue."""
    y = np.r_[np.ones(n_tumour), np.zeros(n_normal)].astype(int)
    X = rng.normal(0, 1, (len(y), G)) + batch_shift
    effect = np.zeros(G)
    effect[:N_TUMOUR_PROG] = rng.choice([-1, 1], N_TUMOUR_PROG) * rng.uniform(0.8, 2.5, N_TUMOUR_PROG)
    X += y[:, None] * effect[None, :]
    prog = rng.normal(0, 1, len(y))  # latent prognostic state, present in all tissue
    X[:, N_TUMOUR_PROG:N_TUMOUR_PROG + N_PROGNOSTIC] += prog[:, None] * 0.9
    return X, y, prog


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(7)
    Xd, yd, _ = simulate(60, 60, rng)                       # discovery: merged GEO-style cohort
    Xv, yv, prog_v = simulate(200, 40, rng, batch_shift=0.3)  # validation: TCGA-style, with survival
    tum = yv == 1
    hazard = np.exp(0.8 * prog_v[tum])
    time = rng.exponential(60 / hazard)
    censor = rng.uniform(20, 120, tum.sum())
    event, time = (time < censor).astype(int), np.minimum(time, censor)

    consensus = np.intersect1d(degs(Xd, yd), degs(Xv, yv))
    sel = select_features(Xd, yd, consensus)
    core = sorted(core_genes(sel))
    auc_all = single_gene_auc(Xd, yd)

    # reality check 1: stability under bootstrap resampling of the discovery cohort
    boot_cores, counts = [], np.zeros(G)
    for b in range(15):
        idx = rng.choice(len(yd), len(yd), replace=True)
        c = core_genes(select_features(Xd[idx], yd[idx], consensus, seed=b))
        boot_cores.append(c)
        counts[list(c)] += 1
    jacc = [len(a & b) / max(len(a | b), 1) for i, a in enumerate(boot_cores) for b in boot_cores[i + 1:]]

    # reality check 2: is "tumour vs normal" discrimination the same as prognosis?
    cidx = np.array([c_index(Xv[tum, g], time, event) for g in range(G)])
    cidx = np.maximum(cidx, 1 - cidx)

    rows = [
        {"check": "consensus DEGs", "value": len(consensus)},
        {"check": "genes kept by each selector", "value": ", ".join(f"{k} {len(v)}" for k, v in sel.items())},
        {"check": "core genes (intersection)", "value": len(core)},
        {"check": "core genes' AUC, tumour vs normal (min)", "value": round(auc_all[core].min(), 3) if core else None},
        {"check": "ALL genes with AUC > 0.85, tumour vs normal", "value": int((auc_all > 0.85).sum())},
        {"check": "mean pairwise Jaccard of bootstrap core sets", "value": round(float(np.mean(jacc)), 3)},
        {"check": "original core genes found in >= 80% of bootstraps", "value": int((counts[core] >= 12).sum())},
        {"check": "core genes' survival C-index in tumours (median)", "value": round(float(np.median(cidx[core])), 3) if core else None},
        {"check": "prognostic-programme genes' C-index (median)", "value": round(float(np.median(cidx[N_TUMOUR_PROG:N_TUMOUR_PROG + N_PROGNOSTIC])), 3)},
        {"check": "prognostic genes among consensus DEGs", "value": int(np.isin(np.arange(N_TUMOUR_PROG, N_TUMOUR_PROG + N_PROGNOSTIC), consensus).sum())},
    ]
    table = pd.DataFrame(rows)
    table.to_csv("results/summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].hist(auc_all, bins=40, color="#bbbbbb")
    for g in core:
        axes[0].axvline(auc_all[g], color="#c44e52", lw=1)
    axes[0].axvline(0.85, color="k", ls="--")
    axes[0].set_xlabel("single-gene AUC, tumour vs normal")
    axes[0].set_ylabel("genes")
    axes[0].set_title(f"'AUC > 0.85' is not rare: {(auc_all > 0.85).sum()} genes pass\n(red: the pipeline's {len(core)} core genes)")

    freq = np.sort(counts[counts > 0])[::-1] / len(boot_cores)
    axes[1].bar(np.arange(len(freq)), 100 * freq, color="#4c72b0")
    axes[1].set_xlabel("genes ever chosen as 'core', sorted")
    axes[1].set_ylabel("% of bootstrap reruns choosing it")
    axes[1].set_title(f"Resample the patients and the core set changes\n(mean Jaccard between reruns {np.mean(jacc):.2f})")

    grp = np.where(np.arange(G) < N_TUMOUR_PROG, "tumour programme", "other").astype(object)
    grp[N_TUMOUR_PROG:N_TUMOUR_PROG + N_PROGNOSTIC] = "prognostic programme"
    for name, c, size in [("other", "#dddddd", 8), ("tumour programme", "#bbbbbb", 8), ("prognostic programme", "#55a868", 40)]:
        m = grp == name
        axes[2].scatter(auc_all[m], cidx[m], s=size, color=c, label=name)
    axes[2].scatter(auc_all[core], cidx[core], s=40, color="#c44e52", label="core genes")
    axes[2].axhline(0.5, color="k", lw=0.8)
    axes[2].set_xlabel("AUC, tumour vs normal (discovery)")
    axes[2].set_ylabel("survival C-index among tumours (validation)")
    axes[2].set_title("Telling tumour from normal is not prognosis:\nthe survival genes were never DEGs")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/demo.png", dpi=120)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
