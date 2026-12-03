#!/usr/bin/env python3
"""analyze.py -- turns results/results.csv (written by run_benchmark.sh) into the tables and figures of the report.

    python3 scripts/analyze.py [results/results.csv]

Outputs (in results/):  results_tables.md, fig_speedup.png, fig_breakdown.png, fig_ghost.png
Metrics (lecture Ch.7):  speed-up S = T_seq / T_par,  efficiency E = S / (P*T),
                         Karp-Flatt experimentally determined serial fraction  e = (1/S - 1/p) / (1 - 1/p).
"""
import csv, sys, os, statistics as st
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results/results.csv"
outdir = os.path.dirname(path) or "."
rows = list(csv.DictReader(open(path)))
if not rows:
    sys.exit("empty results file")

def key(r): return (r["mode"], int(r["procs"]), int(r["threads"]), int(r["ghost"]))
groups = defaultdict(list)
for r in rows:
    groups[key(r)].append(r)

def med(rs, f): return st.median(float(r[f]) for r in rs)

seq_keys = [k for k in groups if k[0] == "seq"]
if not seq_keys:
    sys.exit("no sequential runs found in the results file")
seq = groups[seq_keys[0]]
T_seq, T_seq_tot = med(seq, "t_loop"), med(seq, "t_total")
N, iters = seq[0]["N"], seq[0]["iters"]

table = []
for k in sorted(groups, key=lambda k: (k[0] != "seq", k[0], k[3], k[1], k[2])):
    mode, P, T, G = k
    rs = groups[k]
    tl, tt = med(rs, "t_loop"), med(rs, "t_total")
    p = P * T
    S, St = T_seq / tl, T_seq_tot / tt
    E = S / p
    kf = ((1 / S - 1 / p) / (1 - 1 / p)) if p > 1 else float("nan")
    table.append(dict(mode=mode, P=P, T=T, G=G, p=p, tl=tl, tt=tt, S=S, St=St, E=E, kf=kf,
                      comp=med(rs, "t_comp"), comm=med(rs, "t_comm"), n=len(rs),
                      sd=(st.pstdev(float(r["t_loop"]) for r in rs) if len(rs) > 1 else 0.0)))

with open(os.path.join(outdir, "results_tables.md"), "w") as f:
    f.write(f"Map {N}x{N}, {iters} iterations; medians of the repetitions (n = number of repetitions).\n\n")
    f.write("| version | procs P | threads T | ghost G | workers P*T | T_loop [s] | std [s] | T_total [s] | S_loop | S_total | E | Karp-Flatt e | comp [s] | comm [s] | comm % | n |\n")
    f.write("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|\n")
    for r in table:
        kf = "-" if r["kf"] != r["kf"] else f"{r['kf']:.3f}"
        share = 100 * r["comm"] / (r["comp"] + r["comm"]) if (r["comp"] + r["comm"]) > 0 else 0
        f.write(f"| {r['mode']} | {r['P']} | {r['T']} | {r['G']} | {r['p']} | {r['tl']:.3f} | {r['sd']:.3f} | {r['tt']:.3f} | "
                f"{r['S']:.2f} | {r['St']:.2f} | {r['E']:.2f} | {kf} | {r['comp']:.3f} | {r['comm']:.3f} | {share:.1f} | {r['n']} |\n")
print(open(os.path.join(outdir, "results_tables.md")).read())

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib not installed: tables written, figures skipped")

# ---- figure 1: speed-up vs number of workers (P*T) for sync / async(G=1) -------------------------
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for mode, mk in (("sync", "o-"), ("async", "s--")):
    pts = sorted((r["p"], r["S"]) for r in table if r["mode"] == mode and r["G"] in (0, 1))
    if pts:
        agg = defaultdict(list)
        for p, s in pts: agg[p].append(s)
        xs = sorted(agg); ax.plot(xs, [max(agg[x]) for x in xs], mk, label=mode + " (best T for each P*T)")
mx = max([r["p"] for r in table] + [1])
ax.plot([1, mx], [1, mx], ":", color="gray", label="ideal (linear)")
ax.set_xlabel("workers = MPI processes x OpenMP threads"); ax.set_ylabel("speed-up  T_seq / T_par")
ax.set_title(f"Speed-up, {N}x{N}, {iters} iterations"); ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_speedup.png"), dpi=150); plt.close(fig)

# ---- figure 2: computation / communication breakdown ----------------------------------------------
cfg = [r for r in table if r["mode"] in ("sync", "async") and r["G"] in (0, 1)]
if cfg:
    cfg.sort(key=lambda r: (r["P"], r["T"], r["mode"]))
    labels = [f"{r['mode']}\nP={r['P']},T={r['T']}" for r in cfg]
    fig, ax = plt.subplots(figsize=(max(6.4, 0.7 * len(cfg)), 4.2))
    ax.bar(labels, [r["comp"] for r in cfg], label="computation")
    ax.bar(labels, [r["comm"] for r in cfg], bottom=[r["comp"] for r in cfg], label="communication / waiting")
    ax.set_ylabel("time [s] (max over ranks)"); ax.set_title("Where does the time go?"); ax.legend()
    plt.setp(ax.get_xticklabels(), fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_breakdown.png"), dpi=150); plt.close(fig)

# ---- figure 3: ghost depth sweep ------------------------------------------------------------------
gs = sorted((r["G"], r["tl"], r["P"], r["T"]) for r in table if r["mode"] == "async")
if gs:
    pm = max(x[2] for x in gs); tm = max(x[3] for x in gs)
    sel = [(g, t) for g, t, p, th in gs if p == pm and th == tm]
    if len(sel) > 1:
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        ax.plot([g for g, _ in sel], [t for _, t in sel], "o-")
        ax.set_xlabel("ghost depth G (steps between exchanges)"); ax.set_ylabel("T_loop [s]")
        ax.set_title(f"Asynchronous version, P={pm}, T={tm}"); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_ghost.png"), dpi=150); plt.close(fig)
print("figures written to", outdir)
