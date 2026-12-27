"""Tables derived from the stored outer predictions."""
from common import *
from scipy.stats import binomtest
from sklearn.metrics import f1_score, matthews_corrcoef, confusion_matrix
a = archive(); y = a.state; rail = a.rail.sum(1) > 0
def load(rep, ch="12"):
    rep = "hyb_4_5" if rep == "hyb_all_t5" else rep
    return json.load(open(os.path.join(RES, f"svm_{rep}_{ch}.json")))
def assemble(folds):
    lab = np.zeros((60, 60), int)
    for f in folds: lab[f["test"]] = f["labels"]
    return lab
def rk(p, s=42, ch="12"):          # penalty selected by grouped inner recording votes
    return assemble(json.load(open(os.path.join(RES, f"rocketg_{ch}_{p}_s{s}.json")))["folds"])
def stats(lab):
    v, s, _ = svm.vote(lab); L, N = y != 3, y == 3
    return dict(ok=int((v == y).sum()), f1=round(f1_score(y, v, average="macro"), 3), mcc=round(matthews_corrcoef(y, v), 3), FA=int((v[N] != 3).sum()), ML=int((v[L] == 3).sum()), windows=round(100 * (lab == y[:, None]).mean(), 2))
def mcn(u, v):
    b, c = int((u & ~v).sum()), int((~u & v).sum()); return b, c, 1.0 if b + c == 0 else binomtest(min(b, c), b + c).pvalue
PR = ("condition", "flow", "layout"); S = dict(ablation={}, grids={}, cm={}, rc={}, clip={})
for r in list(REPS) + list(GRIDS):
    if not os.path.exists(os.path.join(RES, f"svm_{r}_12.json")): continue
    d = load(r); row = {p: stats(assemble(d["protocols"][p]["folds"])) for p in PR}
    lin = sum(f["config"][0] == "linear" for p in PR[:2] for f in d["protocols"][p]["folds"])
    S["ablation"][r] = dict(dim=d["dim"], linear=lin, **row); print(r, d["dim"], lin, [(row[p]["ok"], row[p]["f1"], row[p]["FA"], row[p]["ML"], row[p]["windows"]) for p in PR])
hy = {p: assemble(load("hyb_4_5")["protocols"][p]["folds"]) for p in PR}
for r in list(REPS)[:-1]:
    for p in PR[:2]:
        u = svm.vote(hy[p])[0] == y; v = svm.vote(assemble(load(r)["protocols"][p]["folds"]))[0] == y; print("McNemar hybrid v", r, p, mcn(u, v))
print("== nested coding grid + nested SVM")
for p in PR[:2]:
    F = {g: load(g)["protocols"][p]["folds"] for g in GRIDS}; ok = 0; sel = []; lab = np.zeros((60, 60), int)
    for k in range(len(F["hyb_64_t1"])):
        best = max((v[2], -gi, -ci) for gi, g in enumerate(GRIDS) for ci, v in enumerate(F[g][k]["inner"]))
        g = list(GRIDS)[-best[1]]; # setting inside the grid is the one stored
        lab[F[g][k]["test"]] = F[g][k]["labels"]; sel.append((g, F[g][k]["config"], best[0], F[g][k]["n_inner"]))
    S["grids"][p] = dict(sel=sel, **stats(lab)); print(p, stats(lab), sel, "McNemar v fixed", mcn(svm.vote(hy[p])[0] == y, svm.vote(lab)[0] == y))
for p in PR:
    S["cm"]["hyb_" + p] = confusion_matrix(y, svm.vote(hy[p])[0], labels=range(5)); S["cm"]["rocket_" + p] = confusion_matrix(y, svm.vote(rk(p))[0], labels=range(5))
    print(p, "ROCKET s42", stats(rk(p))); print(S["cm"]["hyb_" + p].tolist(), S["cm"]["rocket_" + p].tolist())
for t in ("BR", "LO"):
    m = a.layout == t
    for n, l in (("hyb", hy["layout"]), ("rocket", rk("layout"))):
        S["cm"][f"{n}_to_{t}"] = confusion_matrix(y[m], svm.vote(l)[0][m], labels=range(5)); print("to", t, n, S["cm"][f"{n}_to_{t}"].tolist())
print("== risk-coverage")
def curve(lab):
    v, s, _ = svm.vote(lab); e = (v != y).astype(float); o = np.argsort(-s, kind="stable"); s, e = s[o], e[o]
    ee = e.copy()
    for u in np.unique(s): ee[s == u] = e[s == u].mean()          # expected errors inside a tie
    return np.cumsum(ee), s, v
for p in PR[:2]:
    for n, l in (("MRH-SVM", hy[p]), ("Slopes-SVM", assemble(load("slopes_1")["protocols"][p]["folds"])), ("MiniROCKET", rk(p))):
        E, s, v = curve(l); k = np.arange(1, 61); risk = E / k
        at = {c: (int(np.ceil(c * 60 - 1e-9)), round(E[int(np.ceil(c * 60 - 1e-9)) - 1], 2)) for c in (.7, .8, .9, .95, 1)}
        S["rc"][f"{n}_{p}"] = dict(errors=E, share=s, aurc=risk.mean(), at=at); err = np.sort(svm.vote(l)[1][v != y])
        print(n, p, "AURC x1000 %.2f" % (1000 * risk.mean()), at, "review 2/6/12/17:", [round(E[59 - r], 2) for r in (2, 6, 12, 17)], "error shares", err.round(3), "median share", np.median(s))
print("== clipping"); T = a.condition
print("rail pairs by condition", {c: int(rail[T == c].sum()) for c in data.CONDITIONS}, "by state", {data.STATES[k]: int(rail[y == k].sum()) for k in range(5)}, "by layout", {l: int(rail[a.layout == l].sum()) for l in ("BR", "LO")})
for p in PR[:2]:
    v = svm.vote(hy[p])[0]; q = svm.vote(rk(p))[0]
    for n, m in (("rail", rail), ("no rail", ~rail), ("all", rail | True)):
        S["clip"][f"{p}_{n}"] = [int(m.sum()), int((v == y)[m].sum()), f1_score(y[m], v[m], average="macro"), int((q == y)[m].sum()), f1_score(y[m], q[m], average="macro")]; print(p, n, S["clip"][f"{p}_{n}"])
    for i in np.flatnonzero(v != y): print("  hyb error", p, a.names[i], "->", data.STATES[v[i]], "share", svm.vote(hy[p])[1][i], "rail", rail[i])
    for i in np.flatnonzero(q != y): print("  rocket error", p, a.names[i], "->", data.STATES[q[i]], "share", svm.vote(rk(p))[1][i])
print("== omitted leak types, paired")
om = {n: {(r["omit"], r["cond"], r["rec"]): r for r in json.load(open(os.path.join(RES, f"omitted_{n}_12.json")))["supervised"]} for n in ("hyb_4_5", "slopes_1")}
S["omitted_paired"] = {}
for n, m in (("all", None), ("BR", "BR"), ("LO", "LO")):
    k = [q for q, r in om["hyb_4_5"].items() if r["leak"] and m in (None, r["layout"])]
    u, v = (np.array([om[z][q]["share"] > .5 for q in k]) for z in ("hyb_4_5", "slopes_1")); S["omitted_paired"][n] = [len(k), int(u.sum()), int(v.sum()), *mcn(u, v)]; print(n, S["omitted_paired"][n])
dump("summary.json", S)
