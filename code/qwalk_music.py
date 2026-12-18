"""
Reproducible code for
  I. A. Aremu, "Quantum music via quantum Markov chains:
  coined and Szegedy quantum walks on musical graphs".

All walks below are exactly unitary (checked numerically).  Running
    python3 -I qwalk_music.py <output_dir>
regenerates every figure (EPS + PDF), every number quoted in the paper
(results.json) and the MIDI files of the four-voice compositions.
"""
import json
import sys
import os
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(OUT, exist_ok=True)
RES = {}
plt.rcParams.update({"font.size": 7.5, "font.family": "serif",
                     "mathtext.fontset": "cm", "axes.linewidth": 0.6})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".eps"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def is_unitary(U, tol=1e-10):
    return np.allclose(U.conj().T @ U, np.eye(U.shape[0]), atol=tol)


def tv(p, q):
    return 0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum()


def stationary(K):
    w, V = np.linalg.eig(K.T)
    i = np.argmin(np.abs(w - 1))
    pi = np.real(V[:, i])
    return pi / pi.sum()


def entropy(p):
    p = np.asarray(p)
    p = p[p > 1e-15]
    return float(-(p * np.log2(p)).sum())


# ---------------------------------------------------------------------------
# 1. Classical facts used in Section 2
# ---------------------------------------------------------------------------
def hitting_times(P, target):
    n = P.shape[0]
    idx = [i for i in range(n) if i != target]
    Q = P[np.ix_(idx, idx)]
    h = np.linalg.solve(np.eye(n - 1) - Q, np.ones(n - 1))
    out = np.zeros(n)
    out[idx] = h
    return out


C4 = np.zeros((4, 4))
for v in range(4):
    C4[v, (v + 1) % 4] = C4[v, (v - 1) % 4] = 0.5
RES["C4_hitting_adjacent"] = float(hitting_times(C4, 1)[0])
RES["C4_hitting_opposite"] = float(hitting_times(C4, 2)[0])
RES["C4_commute_adjacent"] = float(hitting_times(C4, 1)[0] + hitting_times(C4, 0)[1])
# commute time identity c = 2|E| R_eff ; on C4 adjacent R_eff = 1*3/4
RES["C4_commute_formula"] = 2 * 4 * (1 * 3 / 4)


def tmix(P, eps=0.25, tmax=10000):
    pi = stationary(P)
    Pt = np.eye(P.shape[0])
    for t in range(1, tmax):
        Pt = Pt @ P
        if max(tv(Pt[i], pi) for i in range(P.shape[0])) <= eps:
            return t
    return None


mix = {}
for n in (8, 16, 32, 64):
    Kn = (np.ones((n, n)) - np.eye(n)) / (n - 1)
    Cn = np.zeros((n, n))
    for v in range(n):
        Cn[v, v] += 0.5
        Cn[v, (v + 1) % n] += 0.25
        Cn[v, (v - 1) % n] += 0.25
    mix[n] = {"complete": tmix(Kn), "lazy_cycle": tmix(Cn)}
RES["mixing_times_eps_0.25"] = mix

# ---------------------------------------------------------------------------
# 2. Coined walk on the 3-cycle (worked example, Section 3.3)
#    coin |0> = clockwise (v -> v+1), |1> = anticlockwise (v -> v-1)
# ---------------------------------------------------------------------------
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)


def moving_shift_cycle(n):
    S = np.zeros((2 * n, 2 * n))
    for v in range(n):
        S[2 * ((v + 1) % n) + 0, 2 * v + 0] = 1
        S[2 * ((v - 1) % n) + 1, 2 * v + 1] = 1
    return S


def cycle_walk(n, coin, psi0, T):
    S = moving_shift_cycle(n)
    U = S @ np.kron(np.eye(n), coin)
    assert is_unitary(U)
    probs, psi = [], psi0.copy()
    for _ in range(T + 1):
        probs.append((np.abs(psi.reshape(n, 2)) ** 2).sum(1))
        psi = U @ psi
    return np.array(probs), U


psi0 = np.zeros(6, dtype=complex)
psi0[0] = psi0[1] = 1 / np.sqrt(2)            # |0> (x) |+>
p3, U3 = cycle_walk(3, H, psi0, 3)
RES["three_cycle_probs_t0_to_t3"] = p3.round(6).tolist()

# ---------------------------------------------------------------------------
# 3. Coin comparison on the 5-cycle (Section 5.1, Figure 2)
# ---------------------------------------------------------------------------
n5, T5 = 5, 11
psi5 = np.zeros(2 * n5, dtype=complex)
psi5[0], psi5[1] = 1 / np.sqrt(2), 1j / np.sqrt(2)   # |0>(|0>+i|1>)/sqrt2
coins = {"Hadamard $H$": H, "Identity $I$": I2, "Pauli $X$": X,
         "Pauli $Y$": Y, "Pauli $Z$": Z}
P5 = {k: cycle_walk(n5, c, psi5, T5)[0] for k, c in coins.items()}
RES["coin_XY_maxdiff"] = float(np.abs(P5["Pauli $X$"] - P5["Pauli $Y$"]).max())
RES["coin_IZ_maxdiff"] = float(np.abs(P5["Identity $I$"] - P5["Pauli $Z$"]).max())
RES["coin_H_vs_I_maxdiff"] = float(np.abs(P5["Hadamard $H$"] - P5["Identity $I$"]).max())
# classical comparison: simple random walk on C5 from vertex 0
Pc5 = np.zeros((5, 5))
for v in range(5):
    Pc5[v, (v + 1) % 5] = Pc5[v, (v - 1) % 5] = 0.5
cl = [np.linalg.matrix_power(Pc5, t)[0] for t in range(T5 + 1)]
RES["coin_H_prob_table"] = P5["Hadamard $H$"].round(4).tolist()

fig, axes = plt.subplots(1, 6, figsize=(7.4, 2.1), sharey=True)
panels = list(P5.items()) + [("Classical SRW", np.array(cl))]
for ax, (name, M) in zip(axes, panels):
    im = ax.imshow(M.T, origin="lower", aspect="auto", cmap="Greys",
                   vmin=0, vmax=1, extent=(-0.5, T5 + 0.5, -0.5, n5 - 0.5))
    ax.set_title(name, fontsize=7.5)
    ax.set_xlabel("step $t$")
    ax.set_xticks([0, 5, 10])
axes[0].set_ylabel("vertex $v$")
axes[0].set_yticks(range(5))
cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
cb.set_label(r"$\Pr[X_t=v]$")
save(fig, "fig_coins")

# ---------------------------------------------------------------------------
# 4. Szegedy walk: generic construction (works for any row-stochastic P)
# ---------------------------------------------------------------------------
def szegedy_operator(P):
    n = P.shape[0]
    sq = np.sqrt(P)
    A = np.zeros((n * n, n * n))
    B = np.zeros((n * n, n * n))
    for x in range(n):
        phi = np.kron(np.eye(n)[x], sq[x])          # |x> (x) sum_y sqrt(P_xy)|y>
        A += np.outer(phi, phi)
    for y in range(n):
        psi = np.kron(sq[y], np.eye(n)[y])          # sum_x sqrt(P_yx)|x> (x) |y>
        B += np.outer(psi, psi)
    assert np.allclose(A @ A, A) and np.allclose(B @ B, B)
    W = (2 * B - np.eye(n * n)) @ (2 * A - np.eye(n * n))
    assert is_unitary(W)
    return W, A, B


def szegedy_first_register(P, W, x0, T):
    n = P.shape[0]
    psi = np.kron(np.eye(n)[x0], np.sqrt(P[x0]))
    out = []
    for _ in range(T + 1):
        out.append((np.abs(psi.reshape(n, n)) ** 2).sum(1))
        psi = W @ psi
    return np.array(out)


# The 6-vertex example graph (vertices 1..6 stored as 0..5)
E6 = [(1, 2), (1, 3), (1, 5), (1, 6), (2, 3), (2, 6), (3, 4)]
G6 = nx.Graph()
G6.add_nodes_from(range(1, 7))
G6.add_edges_from(E6)
A6 = nx.to_numpy_array(G6, nodelist=range(1, 7))
P6 = A6 / A6.sum(1, keepdims=True)
W6, _, _ = szegedy_operator(P6)
S6 = szegedy_first_register(P6, W6, 0, 6)
C6 = np.array([np.linalg.matrix_power(P6, t)[0] for t in range(7)])
RES["szegedy6_quantum"] = S6.round(4).tolist()
RES["szegedy6_classical"] = C6.round(4).tolist()
RES["six_vertex_degrees"] = [int(d) for _, d in sorted(G6.degree())]

# spectral check: eigenphases of W vs eigenvalues of discriminant D
D6 = np.sqrt(P6 * P6.T)
lamD = np.sort(np.linalg.eigvalsh(D6))
ev = np.linalg.eigvals(W6)
cosW = np.sort(np.real(ev))
RES["discriminant_eigs"] = lamD.round(6).tolist()
RES["W_eigs_cos_on_busy_subspace_check"] = bool(
    all(np.min(np.abs(np.real(ev) - np.cos(np.arccos(np.clip(2 * l * l - 1, -1, 1))))) < 1e-8
        for l in lamD))

fig, axes = plt.subplots(2, 1, figsize=(5.4, 4.6), sharex=True)
for ax, M, ttl in [(axes[0], S6, "Szegedy walk, first register"),
                   (axes[1], C6, "Classical walk $e_1P^t$")]:
    im = ax.imshow(M.T, origin="lower", aspect="auto", cmap="Greys", vmin=0,
                   vmax=1, extent=(-0.5, 6.5, 0.5, 6.5))
    ax.set_title(ttl, fontsize=8)
    ax.set_ylabel("vertex")
    ax.set_yticks(range(1, 7))
    for t in range(7):
        for v in range(6):
            val = M[t, v]
            ax.text(t, v + 1, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if val > 0.55 else "black")
axes[1].set_xlabel("step $t$")
cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
save(fig, "fig_szegedy6")

# figure of the 6-vertex graph and its bipartite double cover
fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.9))
pos = nx.circular_layout(G6)
nx.draw_networkx(G6, pos, ax=axes[0], node_color="white", edgecolors="black",
                 node_size=330, font_size=9, width=0.8)
axes[0].set_title("(a) graph $G$", fontsize=9)
axes[0].axis("off")
Bc = nx.Graph()
for u, v in E6:
    Bc.add_edge(("x", u), ("y", v))
    Bc.add_edge(("x", v), ("y", u))
posb = {("x", i): (0, -i) for i in range(1, 7)}
posb.update({("y", i): (1.6, -i) for i in range(1, 7)})
nx.draw_networkx_edges(Bc, posb, ax=axes[1], width=0.7)
nx.draw_networkx_nodes(Bc, posb, ax=axes[1], nodelist=[("x", i) for i in range(1, 7)],
                       node_color="white", edgecolors="black", node_size=330)
nx.draw_networkx_nodes(Bc, posb, ax=axes[1], nodelist=[("y", i) for i in range(1, 7)],
                       node_color="0.8", edgecolors="black", node_size=330)
nx.draw_networkx_labels(Bc, posb, ax=axes[1],
                        labels={k: f"{k[0]}{k[1]}" for k in Bc.nodes}, font_size=7)
axes[1].set_title("(b) bipartite double cover $G'$", fontsize=9)
axes[1].axis("off")
save(fig, "fig_doublecover")

# ---------------------------------------------------------------------------
# 5. Coined walk with flip-flop shift on an undirected graph (arc space)
# ---------------------------------------------------------------------------
def flipflop_operator(Gu):
    arcs = [(v, w) for v in Gu.nodes for w in sorted(Gu.neighbors(v))]
    ix = {a: k for k, a in enumerate(arcs)}
    m = len(arcs)
    S = np.zeros((m, m))
    C = np.zeros((m, m))
    for (v, w), k in ix.items():
        S[ix[(w, v)], k] = 1
    for v in Gu.nodes:
        blk = [ix[(v, w)] for w in sorted(Gu.neighbors(v))]
        d = len(blk)
        Gc = 2 * np.ones((d, d)) / d - np.eye(d)
        C[np.ix_(blk, blk)] = Gc
    U = S @ C
    assert is_unitary(U)
    return U, arcs, ix


def coined_kernel(Gu, U, arcs, ix, N):
    nodes = list(Gu.nodes)
    K = np.zeros((len(nodes), len(nodes)))
    for a, v in enumerate(nodes):
        psi = np.zeros(len(arcs))
        nb = sorted(Gu.neighbors(v))
        for w in nb:
            psi[ix[(v, w)]] = 1 / np.sqrt(len(nb))
        psi = np.linalg.matrix_power(U, N) @ psi
        for k, (x, _) in enumerate(arcs):
            K[a, nodes.index(x)] += abs(psi[k]) ** 2
    return K


def szegedy_kernel(P, W, N):
    n = P.shape[0]
    WN = np.linalg.matrix_power(W, N)
    K = np.zeros((n, n))
    for x in range(n):
        psi = WN @ np.kron(np.eye(n)[x], np.sqrt(P[x]))
        K[x] = (np.abs(psi.reshape(n, n)) ** 2).sum(1)
    return K


# ---------------------------------------------------------------------------
# 6. Four musicians: modal triad graphs (Section 6)
# ---------------------------------------------------------------------------
PCS = ["F", "G", "A", "Bb", "C", "D", "E"]          # F-major collection
SYMB = {"F": "F", "G": "Gm", "A": "Am", "Bb": "B$\\flat$", "C": "C", "D": "Dm",
        "E": "E$^\\circ$"}
MODES = {"F Ionian": "F", "G Dorian": "G", "A Phrygian": "A", "C Mixolydian": "C"}
INSTR = {"F Ionian": 0, "G Dorian": 40, "A Phrygian": 73, "C Mixolydian": 71}
DYN = ["pp", "p", "mp", "mf", "f"]
VEL = {"pp": 40, "p": 55, "mp": 70, "mf": 85, "f": 100}
DUR = [0.125, 0.25, 0.5, 1.0]            # fractions of a whole note
NNODES, NSZ, NCO, MEVENTS = 8, 5, 7, 64


def triad(root):
    i = PCS.index(root)
    return tuple(PCS[(i + k) % 7] for k in (0, 2, 4))


rng = np.random.default_rng(2025)
musicians = {}
for mode, final in MODES.items():
    roots = [final] + list(rng.choice(PCS, NNODES - 1))
    nodes = [(triad(r), DYN[rng.integers(5)], DUR[rng.integers(4)]) for r in roots]
    Gd = nx.DiGraph()
    Gd.add_nodes_from(range(NNODES))
    for i in range(NNODES):
        tg = rng.choice([j for j in range(NNODES) if j != i], 2, replace=False)
        for j in tg:
            Gd.add_edge(i, int(j))
    # guarantee strong connectivity by a Hamiltonian cycle if needed
    musicians_fallback = not nx.is_strongly_connected(Gd)
    if musicians_fallback:
        for i in range(NNODES):
            Gd.add_edge(i, (i + 1) % NNODES)
    P = nx.to_numpy_array(Gd, nodelist=range(NNODES))
    P = P / P.sum(1, keepdims=True)
    pi = stationary(P)
    Pstar = (pi[None, :] * P.T) / pi[:, None]       # time reversal P*
    R = 0.5 * (P + Pstar)                           # additive reversibilisation
    musicians[mode] = {"nodes": nodes, "G": Gd, "P": P, "R": R,
                       "cycle_added": musicians_fallback}

summary = {}
for mode, d in musicians.items():
    P, Gd, R = d["P"], d["G"], d["R"]
    Wraw, _, _ = szegedy_operator(P)
    Kraw = szegedy_kernel(P, Wraw, NSZ)
    W, _, _ = szegedy_operator(R)
    Ksz = szegedy_kernel(R, W, NSZ)
    RN = np.linalg.matrix_power(R, NSZ)
    recip = sum(1 for (u, v) in Gd.edges if Gd.has_edge(v, u))
    Gu = Gd.to_undirected()
    U, arcs, ix = flipflop_operator(Gu)
    Kco = coined_kernel(Gu, U, arcs, ix, NCO)
    Au = nx.to_numpy_array(Gu, nodelist=range(NNODES))
    Pu = Au / Au.sum(1, keepdims=True)
    PN = np.linalg.matrix_power(P, NSZ)
    PuN = np.linalg.matrix_power(Pu, NCO)
    d.update(Ksz=Ksz, Kco=Kco)
    reversible = bool(np.allclose(stationary(P)[:, None] * P,
                                  (stationary(P)[:, None] * P).T))
    summary[mode] = {
        "arcs_directed": Gd.number_of_edges(),
        "edges_undirected": Gu.number_of_edges(),
        "reversible": reversible,
        "reciprocated_arcs": recip,
        "cycle_added": d["cycle_added"],
        "raw_szegedy_stay_prob": float(np.mean(np.diag(Kraw))),
        "raw_szegedy_frozen_nodes": int(np.sum(np.diag(Kraw) > 1 - 1e-9)),
        "mean_TV_Ksz_vs_RN": float(np.mean([tv(Ksz[i], RN[i]) for i in range(NNODES)])),
        "H_pi_R": entropy(stationary(R)),
        "self_return_RN": float(np.mean(np.diag(RN))),
        "mean_TV_Kco_vs_PuN": float(np.mean([tv(Kco[i], PuN[i]) for i in range(NNODES)])),
        "H_pi_classical": entropy(stationary(P)),
        "H_pi_szegedy": entropy(stationary(Ksz)),
        "H_pi_coined": entropy(stationary(Kco)),
        "H_pi_classical_undirected": entropy(stationary(Pu)),
        "self_return_szegedy": float(np.mean(np.diag(Ksz))),
        "self_return_classical": float(np.mean(np.diag(PN))),
        "max_row_TV_Ksz_vs_RN": float(max(tv(Ksz[i], RN[i]) for i in range(NNODES))),
        "nodes": [(" ".join(c), dyn, dur) for c, dyn, dur in d["nodes"]],
    }
RES["musicians"] = summary
RES["max_entropy_8"] = float(np.log2(8))

fig, axes = plt.subplots(2, 2, figsize=(6.6, 6.6))
for ax, (mode, d) in zip(axes.flat, musicians.items()):
    Gd = d["G"]
    pos = nx.circular_layout(Gd)
    lab = {i: f"{i}: {SYMB[c[0]]}\n{dyn}, {dur:g}" for i, (c, dyn, dur) in enumerate(d["nodes"])}
    nx.draw_networkx_nodes(Gd, pos, ax=ax, node_color=["0.85"] + ["white"] * 7,
                           edgecolors="black", node_size=1050)
    nx.draw_networkx_edges(Gd, pos, ax=ax, node_size=1050, arrowsize=7,
                           width=0.7, connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_labels(Gd, pos, labels=lab, ax=ax, font_size=6.5)
    ax.set_title(mode, fontsize=8.5)
    ax.axis("off")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
save(fig, "fig_musicians")

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
mode0 = "F Ionian"
d0 = musicians[mode0]
for ax, (M, ttl) in zip(axes, [(np.linalg.matrix_power(d0["R"], NSZ), f"classical $\\widetilde P^{{{NSZ}}}$"),
                               (d0["Ksz"], f"Szegedy $K^{{\\rm Sz}}_{{{NSZ}}}$"),
                               (d0["Kco"], f"coined $K^{{\\rm co}}_{{{NCO}}}$")]):
    im = ax.imshow(M, cmap="Greys", vmin=0, vmax=max(0.6, M.max()))
    ax.set_title(ttl, fontsize=8)
    ax.set_xlabel("next node $u$")
    ax.set_xticks(range(8))
axes[0].set_ylabel("current node $v$")
axes[0].set_yticks(range(8))
fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
save(fig, "fig_kernels")


# ---------------------------------------------------------------------------
# 7. Generate the four-voice compositions and write MIDI (type 1)
# ---------------------------------------------------------------------------
def sample_chain(K, start, M, rng):
    seq, v = [], start
    for _ in range(M):
        v = int(rng.choice(len(K), p=K[v] / K[v].sum()))
        seq.append(v)
    return seq


MIDI_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "Bb": 10}


def chord_pitches(ch):
    base = 48 + MIDI_PC[ch[0]]
    out, prev = [], base - 1
    for pc in ch:
        p = 48 + MIDI_PC[pc]
        while p <= prev:
            p += 12
        out.append(p)
        prev = p
    return out


def write_midi(seqs, fname):
    import mido
    tpb = 480
    mf = mido.MidiFile(type=1, ticks_per_beat=tpb)
    tempo = mido.MidiTrack()
    tempo.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(84)))
    mf.tracks.append(tempo)
    for ch_i, (mode, seq) in enumerate(seqs.items()):
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=mode))
        tr.append(mido.Message("program_change", program=INSTR[mode], channel=ch_i))
        nodes = musicians[mode]["nodes"]
        for v in seq:
            chd, dyn, dur = nodes[v]
            ticks = int(round(dur * 4 * tpb))
            ps = chord_pitches(chd)
            for p in ps:
                tr.append(mido.Message("note_on", note=p, velocity=VEL[dyn],
                                       channel=ch_i, time=0))
            for k, p in enumerate(ps):
                tr.append(mido.Message("note_off", note=p, velocity=0, channel=ch_i,
                                       time=ticks if k == 0 else 0))
        mf.tracks.append(tr)
    mf.save(os.path.join(OUT, fname))


rng = np.random.default_rng(46)
seq_sz = {m: sample_chain(d["Ksz"], 0, MEVENTS, rng) for m, d in musicians.items()}
seq_co = {m: sample_chain(d["Kco"], 0, MEVENTS, rng) for m, d in musicians.items()}
seq_cl = {m: sample_chain(np.linalg.matrix_power(d["R"], NSZ), 0, MEVENTS, rng)
          for m, d in musicians.items()}
try:
    write_midi(seq_sz, "szegedy_four_voices.mid")
    write_midi(seq_co, "coined_four_voices.mid")
    write_midi(seq_cl, "classical_four_voices.mid")
    RES["midi_written"] = True
except ImportError:
    RES["midi_written"] = False
RES["first16_szegedy"] = {m: s[:16] for m, s in seq_sz.items()}

with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(RES, f, indent=1)
print(json.dumps({k: v for k, v in RES.items() if k not in ("musicians","first16_szegedy","coin_H_prob_table")}))
print(RES["first16_szegedy"])
for m, s in summary.items():
    print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "nodes"})
    print("   ", s["nodes"])
