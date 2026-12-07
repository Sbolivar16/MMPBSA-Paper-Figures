"""Generate SYNTHETIC gmx_MMPBSA-like output files for the MMPBSA-Paper-Figures examples.
Nothing here comes from a real calculation: values are random processes with realistic magnitudes.
"""
import os, sys, math
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else "example_data"
os.makedirs(OUT, exist_ok=True)
T = 300.0
KB = 0.001987204259
FRAMES = np.arange(1, 5002, 10)          # 501 frames, like interval = 10
N = len(FRAMES)
RES = [("R:A:TYR:45"), ("R:A:ASP:72"), ("R:A:TRP:84"), ("R:A:GLY:118"), ("R:A:GLY:119"), ("R:A:SER:122"),
       ("R:A:TYR:130"), ("R:A:GLU:199"), ("R:A:SER:200"), ("R:A:PRO:287"), ("R:A:LEU:288"), ("R:A:ALA:330"),
       ("R:A:PHE:331"), ("R:A:TYR:334"), ("R:A:TRP:432"), ("R:A:MET:439"), ("R:A:HIE:440"), ("R:A:GLY:441"),
       ("R:A:TYR:442"), ("R:A:ILE:444")]
LIG = "L:B:LIG:530"


def ar1(n, mu, sd, phi, rng):
    x = np.empty(n); x[0] = mu
    e = rng.normal(0, sd * math.sqrt(1 - phi ** 2), n)
    for i in range(1, n):
        x[i] = mu + phi * (x[i - 1] - mu) + e[i]
    return x


SYSTEMS = {
    # name: (vdw, eel, sd_vdw, sd_eel, residue "hot spots" {res: (vdw, ele)}, unbinding episode)
    "Reference": (-31.0, -9.0, 1.6, 1.8, {"R:A:TRP:84": (-2.6, -0.4), "R:A:HIE:440": (-0.9, -1.4), "R:A:TYR:334": (-0.9, -0.1),
                                          "R:A:SER:122": (-0.5, -0.3), "R:A:PHE:331": (-0.8, 0.0)}, None),
    "LigandA": (-36.0, -11.0, 2.6, 2.4, {"R:A:TRP:84": (-3.3, -0.8), "R:A:PRO:287": (-1.3, -0.1), "R:A:PHE:331": (-1.0, -0.2),
                                        "R:A:HIE:440": (-0.8, -0.6), "R:A:GLY:119": (-0.5, -0.5)}, None),
    "LigandB": (-30.0, -17.0, 2.4, 4.0, {"R:A:HIE:440": (-0.9, -1.9), "R:A:GLU:199": (-0.3, -1.6), "R:A:TRP:84": (-1.2, -0.2),
                                        "R:A:MET:439": (-0.9, -0.3), "R:A:TYR:334": (-0.7, -0.2)}, None),
    "LigandC": (-25.0, -6.0, 2.8, 2.6, {"R:A:TRP:432": (-1.4, -0.2), "R:A:TYR:45": (-0.8, -0.4), "R:A:PRO:287": (-0.5, 0.0),
                                        "R:A:LEU:288": (-0.5, 0.0), "R:A:TRP:84": (-0.4, 0.0)}, (0.55, 0.70)),
}


def write_system(name, spec, seed):
    vdw_mu, eel_mu, sdv, sde, hot, unb = spec
    rng = np.random.default_rng(seed)
    vdw = ar1(N, vdw_mu, sdv, 0.93, rng)
    eel = ar1(N, eel_mu, sde, 0.90, rng)
    # slow drift in the first part (equilibration)
    ramp = np.clip(np.arange(N) / (0.25 * N), 0, 1)
    vdw = vdw * (0.85 + 0.15 * ramp); eel = eel * (0.8 + 0.2 * ramp)
    frac = np.ones(N)
    if unb:
        a, b = int(unb[0] * N), int(unb[1] * N)
        frac[a:b] = np.linspace(1, 0.05, b - a) ** 0.5
        frac[b:] = np.minimum(1, np.linspace(0.05, 0.9, N - b))
    vdw *= frac; eel *= frac
    egb = -0.78 * eel + 14.0 * frac + rng.normal(0, 1.2, N)
    esurf = (vdw_mu / 8.5) * frac + rng.normal(0, 0.15, N)
    ggas = vdw + eel; gsolv = egb + esurf; total = ggas + gsolv
    cols = dict(BOND=np.zeros(N), ANGLE=np.zeros(N), DIHED=np.zeros(N), VDWAALS=vdw, EEL=eel,
                **{"1-4 VDW": np.zeros(N), "1-4 EEL": np.zeros(N)}, EGB=egb, ESURF=esurf, GGAS=ggas, GSOLV=gsolv, TOTAL=total)
    names = list(cols)

    # ---------- FINAL_RESULTS csv (Delta only; the notebook only needs Delta) ----------
    with open(os.path.join(OUT, f"FINAL_RESULTS_MMPBSA_{name}.csv"), "w") as fh:
        fh.write("GENERALIZED BORN:\nDelta Energy Terms\nFrame #," + ",".join(names) + "\n")
        for i in range(N):
            fh.write(str(FRAMES[i]) + "," + ",".join(f"{cols[c][i]:.2f}" for c in names) + "\n")
        fh.write("\n\n")

    # ---------- interaction entropy (same algorithm as gmx_MMPBSA) ----------
    kT = KB * T
    avg = np.cumsum(ggas) / np.arange(1, N + 1)
    ie = kT * np.log(np.cumsum(np.exp(np.clip((ggas - avg) / kT, -700, 700))) / np.arange(1, N + 1))
    nseg = int(math.ceil(N * 0.25))
    ie_avg, ie_sd = ie[-nseg:].mean(), ie[-nseg:].std(ddof=1)
    sig = ggas.std(ddof=1)

    # ---------- FINAL_RESULTS dat ----------
    def row(lbl, x):
        sd = x.std(ddof=1); sem = sd / math.sqrt(N)
        return f"{lbl:<20}{x.mean():>10.2f}{sd:>14.2f}{sd:>11.2f}{sem:>13.2f}{sem:>11.2f}\n"
    with open(os.path.join(OUT, f"FINAL_RESULTS_MMPBSA_{name}.dat"), "w") as fh:
        fh.write("| Run on Sun Dec  6 12:00:00 2026\n|\n|gmx_MMPBSA Version=1.6.4 based on MMPBSA.py v.16.0\n"
                 "|*** SYNTHETIC EXAMPLE DATA generated for MMPBSA-Paper-Figures (not a real calculation) ***\n|\n"
                 '|Receptor mask:                  ":1-526"\n|Ligand mask:                    ":527"\n'
                 '|Ligand residue name is:         "LIG"\n|\n'
                 f"|Calculations performed using {N} complex frames\n"
                 f"|Interaction Entropy calculations performed using last {nseg} frames\n|\n"
                 f"|Using temperature = {T:.2f} K\n|All units are reported in kcal/mol\n|\n"
                 "-" * 79 + "\n" + "-" * 79 + "\nNormal [ -TΔS ]\nENTROPY RESULTS (INTERACTION ENTROPY):\n"
                 "Energy Method          Entropy σ(Int. Energy)    Average           SD        SEM\n" + "-" * 79 + "\n"
                 f"GB                          IE{sig:>14.2f}{ie_avg:>11.2f}{ie_sd:>13.2f}{ie_sd / math.sqrt(nseg):>11.2f}\n\n"
                 + "-" * 79 + "\n" + "-" * 79 + "\n\n\nGENERALIZED BORN:\n\n"
                 "Delta (Complex - Receptor - Ligand):\n"
                 "Energy Component       Average     SD(Prop.)         SD   SEM(Prop.)        SEM\n" + "-" * 79 + "\n")
        for c in names[:9]:
            fh.write(row("Δ" + c, cols[c]))
        fh.write("\n")
        for c in ("GGAS", "GSOLV"):
            fh.write(row("Δ" + c, cols[c]))
        fh.write("\n" + row("ΔTOTAL", total) + "-" * 79 + "\n" + "-" * 79 + "\n")
        dg = total.mean() + ie_avg; dge = math.sqrt(total.std(ddof=1) ** 2 + ie_sd ** 2)
        fh.write(f"Using Interaction Entropy Approximation:\nΔG binding = {dg:>9.2f} +/- {dge:>7.2f}\n"
                 + "-" * 79 + "\n" + "-" * 79 + "\n")

    # ---------- per-residue decomposition (Deltas, per frame) ----------
    tdc = {}
    for r in RES + [LIG]:
        v0, e0 = hot.get(r, (rng.uniform(-0.35, 0.0), rng.uniform(-0.2, 0.05)))
        if r == LIG:
            v0, e0 = vdw_mu / 2, eel_mu / 2
        v = ar1(N, v0, abs(v0) * 0.35 + 0.05, 0.9, rng) * frac
        e = ar1(N, e0, abs(e0) * 0.6 + 0.08, 0.85, rng) * frac
        p = -0.75 * e + abs(v0) * 0.35 * frac + rng.normal(0, 0.12, N)
        npol = v0 / 9.0 * frac + rng.normal(0, 0.01, N)
        tdc[r] = np.vstack([np.zeros(N), v, e, p, npol, v + e + p + npol]).T
    parts = {"Total": 1.0, "Sidechain": 0.8, "Backbone": 0.2}
    with open(os.path.join(OUT, f"FINAL_DECOMP_MMPBSA_{name}.csv"), "w") as fh:
        fh.write('"Generalized Born Decomposition Energies\n"\nDELTAS:\n')
        for lab, fct in parts.items():
            fh.write(f"{lab} Decomposition Contribution ({lab[0]}DC)\n"
                     "Frame #,Residue,Internal,van der Waals,Electrostatic,Polar Solvation,Non-Polar Solv.,TOTAL\n")
            for i in range(N):
                for r in RES + [LIG]:
                    vals = tdc[r][i] * (1.0 if r == LIG else fct)
                    fh.write(f"{FRAMES[i]},{r}," + ",".join(f"{x:.2f}" for x in vals) + "\n")
        fh.write('"\n"\n')
    with open(os.path.join(OUT, f"FINAL_DECOMP_MMPBSA_{name}.dat"), "w") as fh:
        fh.write("| Run on Sun Dec  6 12:00:00 2026\n| SYNTHETIC EXAMPLE DATA (MMPBSA-Paper-Figures)\n"
                 "idecomp = 2: Per-residue decomp adding 1-4 interactions to EEL and VDW.\n"
                 "Energy Decomposition Analysis (All units kcal/mol): Generalized Born model\n\nDELTAS:\n")
        for lab, fct in parts.items():
            fh.write(f"{lab} Energy Decomposition:\n"
                     "Residue,Internal,,,van der Waals,,,Electrostatic,,,Polar Solvation,,,Non-Polar Solv.,,,TOTAL,,\n"
                     "," + ",".join(["Avg.", "Std. Dev.", "Std. Err. of Mean"] * 6) + "\n")
            for r in RES + [LIG]:
                M = tdc[r] * (1.0 if r == LIG else fct)
                st = []
                for k in range(6):
                    sd = M[:, k].std(ddof=1)
                    st += [M[:, k].mean(), sd, sd / math.sqrt(N)]
                fh.write(r + "," + ",".join(f"{x}" for x in st) + "\n")
            fh.write("\n")
    print(f"{name}: ΔTOTAL={total.mean():.2f}  -TΔS={ie_avg:.2f}  σ={sig:.2f}  ΔG={dg:.2f}")


for k, (n, s) in enumerate(SYSTEMS.items()):
    write_system(n, s, 100 + k)
