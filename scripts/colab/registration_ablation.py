import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_URL = "https://github.com/vanithamagesh/PulseVessel"
REPO_BRANCH = "main"

SETTINGS = {
    "full (N=256)": {},
    "no annealing": {"n_anneal": 0},
    "no rescue": {"rescue_radius": 0.0},
    "no rescue, no annealing": {"rescue_radius": 0.0, "n_anneal": 0},
    "no ICP": {"icp_iters": 0},
    "no ICP, no annealing": {"icp_iters": 0, "n_anneal": 0},
    "N=64": {"n_particles": 64},
    "N=64, no annealing": {"n_particles": 64, "n_anneal": 0},
    "N=1024": {"n_particles": 1024},
    "N=1024, no annealing": {"n_particles": 1024, "n_anneal": 0},
    "N=16": {"n_particles": 16},
    "no anchor": {"anchor_weight": 1.0},
    "log-odds pooling": {"pooling": "logodds"},
}

REGIMES = {
    "standard": {"p_jump": 0.05, "jump_scale": 8.0, "seed0": 0},
    "strong": {"p_jump": 0.12, "jump_scale": 14.0, "seed0": 1000},
}

ANNEAL_PAIRS = [
    ("full (N=256)", "no annealing"),
    ("no rescue", "no rescue, no annealing"),
    ("no ICP", "no ICP, no annealing"),
    ("N=64", "N=64, no annealing"),
    ("N=1024", "N=1024, no annealing"),
]
JUMP_PX = 8.0


OLD_REFINE = """                        th1 = G.params_from_matrix(A1, center)
                        c0 = est_cost(); old_theta = pf.theta.copy(); pf.theta = pf.theta + (th1 - th0)
                        if est_cost() > c0:"""
V11_REFINE = """                        th1 = G.params_from_matrix(A1, center)
                        if not np.all(np.isfinite(th1)):
                            return
                        c0 = est_cost(); old_theta = pf.theta.copy(); pf.theta = pf.theta + (th1 - th0)
                        if not (est_cost() <= c0):"""
NEW_REFINE = """                        th1 = G.params_from_matrix(A1, center)
                        if not np.all(np.isfinite(th1)) or np.any(np.abs(th1[2:]) > 4 * np.asarray(cfg.prior_sd[2:])):
                            return
                        c0 = est_cost(); old_theta = pf.theta.copy(); pf.theta = pf.theta + (th1 - th0)
                        if not (est_cost() <= c0):"""


def ensure_repo(path):
    path = Path(path)
    if not (path / "dcgvideo").exists():
        subprocess.check_call(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, str(path)])
    p = path / "dcgvideo" / "smc" / "pipeline.py"; code = p.read_text()
    if OLD_REFINE in code:
        p.write_text(code.replace(OLD_REFINE, NEW_REFINE)); print("Applied the refinement safeguard.", flush=True)
    elif V11_REFINE in code:
        p.write_text(code.replace(V11_REFINE, NEW_REFINE)); print("Updated the clone to the refinement safeguard.", flush=True)
    elif NEW_REFINE not in code and "def plausible" not in (path / "dcgvideo" / "smc" / "refine.py").read_text():
        raise RuntimeError("pipeline.py has changed; the refinement safeguard could not be applied")
    sys.path.insert(0, str(path))


def run_clip(task):
    regime, seed, settings, frames, size, noise, repo, device = task
    import cv2
    import torch
    torch.set_num_threads(1); cv2.setNumThreads(1)
    sys.path.insert(0, repo)
    import dcgvideo as V
    from dcgvideo import geometry as G
    from dcgvideo.sim.motion import MotionPrior
    from sklearn.metrics import average_precision_score
    rg = REGIMES[regime]
    try:
        src = V.procedural_fundus(512, seed=seed)
        c = V.render_clip(src, T=frames, out=size, rng=np.random.default_rng(seed), p_disc=1.0,
                          prior=MotionPrior(p_jump=rg["p_jump"], jump_scale=rg["jump_scale"]))
        fr = list(c["frames"])
        oracle = V.make_oracle_predictor(list(c["masks"]), noise=noise, miss_rate=0.15, seed=seed)
        oracle.register(fr)
        cached = [oracle(f) for f in fr]
        index = {f.__array_interface__["data"][0]: t for t, f in enumerate(fr)}
        pred = lambda frame: cached[index[frame.__array_interface__["data"][0]]]
        gt = [G.compose(c["A"][0], G.invert(c["A"][t])) for t in range(frames)]
        step = [float(G.corner_error(gt[t - 1], gt[t], (size, size))) for t in range(1, frames)]
    except Exception as e:
        msg = f"clip: {type(e).__name__}: {e}"[:300]
        return [{"regime": regime, "setting": s, "seed": seed, "device": device, "error": msg} for s in settings]
    out = []
    for setting in settings:
        t0 = time.time()
        try:
            cfg = V.SMCConfig(seed=seed, device=device, **SETTINGS[setting])
            r = V.VideoSMC(pred, cfg).run(fr, ref_idx=0, valid=list(c["valid"]), with_widths=False)
            err = [float(G.corner_error(r["A"][t], gt[t], (size, size))) for t in range(1, frames)]
            y, v = c["masks"][0], c["valid"][0] & r["fused_ref"]["covered"]
            out.append({"regime": regime, "setting": setting, "seed": seed, "device": device, "err": err, "step": step,
                        "ap_single": float(average_precision_score(y[v], r["ref_prob"][v])),
                        "ap_fused": float(average_precision_score(y[v], r["fused_ref"]["prob"][v])),
                        "rescued": int(np.sum(r.get("rescued", 0))), "seconds": round(time.time() - t0, 2)})
        except Exception as e:
            out.append({"regime": regime, "setting": setting, "seed": seed, "device": device,
                        "error": f"{type(e).__name__}: {e}"[:300]})
    return out


def load_done(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def pick_device(name):
    if name == "cpu":
        return "cpu"
    import torch
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}", flush=True)
        return "cuda"
    if name == "cuda":
        print("No GPU found in this runtime, so the run uses the CPU.", flush=True)
    return "cpu"


def run_all(a):
    import multiprocessing as mp
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); log = out / "results.jsonl"
    device = pick_device(a.device)
    if device == "cuda":
        test = run_clip(("standard", 0, ["full (N=256)"], 6, 128, a.noise, a.repo, "cuda"))[0]
        if "error" in test:
            print(f"GPU self-test failed ({test['error']}), so the run uses the CPU instead.", flush=True); device = "cpu"
        else:
            print("GPU self-test passed.", flush=True)
    rows = load_done(log)
    done = {(r["regime"], r["setting"], r["seed"]) for r in rows}
    old_dev = sorted({r.get("device", "cpu") for r in rows})
    if rows and old_dev != [device]:
        print(f"Note: this folder already holds runs made on {', '.join(old_dev)}. Results from different devices can differ "
              f"in the last decimals, so use a new --out folder to keep the whole study on one device.", flush=True)
    tasks = []
    for k in range(a.clips):
        for regime in a.regimes:
            seed = REGIMES[regime]["seed0"] + k
            todo = [s for s in SETTINGS if (regime, s, seed) not in done]
            if todo:
                tasks.append((regime, seed, todo, a.frames, a.size, a.noise, a.repo, device))
    total = a.clips * len(a.regimes) * len(SETTINGS); left = sum(len(t[2]) for t in tasks)
    print(f"{len(done)} of {total} runs already done, {left} to go, {a.workers} workers on {device}", flush=True)
    t0 = time.time(); n = 0; last = 0
    ctx = mp.get_context("spawn" if device == "cuda" else "fork")
    with ctx.Pool(a.workers) as pool, open(log, "a") as f:
        for recs in pool.imap_unordered(run_clip, tasks, chunksize=1):
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
            f.flush(); os.fsync(f.fileno()); n += len(recs)
            if n - last >= 26 or n == left:
                last = n; el = time.time() - t0; eta = el / n * (left - n)
                print(f"{len(done) + n}/{total} runs, {el / 60:.0f} min elapsed, about {eta / 60:.0f} min left", flush=True)


def wilcoxon_p(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float); d = d[d != 0]
    return float(wilcoxon(d).pvalue) if len(d) >= 6 else float("nan")


def boot_ci(d, n=4000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    m = np.array([np.median(d[rng.integers(len(d), size=len(d))]) for _ in range(n)])
    return float(np.median(d)), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k])); adj[k] = run
    return adj


def analyse(a):
    out = Path(a.out); rows = load_done(out / "results.jsonl")
    if not rows:
        print("No results yet."); return
    devs = sorted({r.get("device", "cpu") for r in rows})
    lines = ["# PulseVessel ablation v2, with the refinement safeguard (script v1.3)", "", f"Device(s) used: {', '.join(devs)}." +
             (" Warning: runs from different devices are mixed in this folder." if len(devs) > 1 else ""), ""]
    summary = {}
    for regime in a.regimes:
        R = [r for r in rows if r["regime"] == regime]
        by = {}
        for r in R:
            by.setdefault(r["seed"], {})[r["setting"]] = r
        failed = [r for r in R if "error" in r]
        seeds = sorted(s for s, d in by.items() if len(d) == len(SETTINGS) and not any("error" in x for x in d.values()))
        if not seeds:
            continue
        fail_txt = ", ".join(f"{s}: {sum(r['setting'] == s for r in failed)}" for s in SETTINGS if any(r["setting"] == s for r in failed)) or "none"
        lines += [f"## Regime: {regime} ({len(seeds)} complete clips)", "",
                  f"Runs that stopped with an error (clip left out of every setting): {fail_txt}.", "",
                  "| Setting | Median error (px) | 90th percentile (px) | Within 2 px (%) | Error after jumps (px) | Fused AP | AP gain over single frame | Seconds per clip |",
                  "|---|---|---|---|---|---|---|---|"]
        summary[regime] = {"clips": len(seeds), "settings": {}, "annealing": []}
        for s in SETTINGS:
            e = np.concatenate([by[k][s]["err"] for k in seeds]); st = np.concatenate([by[k][s]["step"] for k in seeds])
            jump = e[st > JUMP_PX]
            apf = np.mean([by[k][s]["ap_fused"] for k in seeds]); aps = np.mean([by[k][s]["ap_single"] for k in seeds])
            sec = np.mean([by[k][s]["seconds"] for k in seeds])
            row = {"median": float(np.median(e)), "p90": float(np.percentile(e, 90)), "within2": float((e <= 2).mean()),
                   "jump_median": float(np.median(jump)) if len(jump) else float("nan"), "n_jump_frames": int(len(jump)),
                   "ap_fused": float(apf), "ap_gain": float(apf - aps), "seconds": float(sec)}
            summary[regime]["settings"][s] = row
            lines.append(f"| {s} | {row['median']:.2f} | {row['p90']:.2f} | {100 * row['within2']:.1f} | {row['jump_median']:.2f} | "
                         f"{row['ap_fused']:.4f} | {row['ap_gain']:+.4f} | {row['seconds']:.1f} |")
        n_j = summary[regime]["settings"]["full (N=256)"]["n_jump_frames"]
        lines += ["", f"Frames after a jump (true step above {JUMP_PX:.0f} px): {n_j}.", "",
                  "### Effect of annealing (paired by clip; negative error change and positive AP change favour annealing)", "",
                  "| With annealing | Without annealing | Change in clip median error, px (95% CI) | p | Change in clip 90th percentile error, px (95% CI) | p | Change in fused AP (95% CI) | p | Holm-adjusted p (error, p90, AP) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        tests = []
        for w, wo in ANNEAL_PAIRS:
            dm = [np.median(by[k][w]["err"]) - np.median(by[k][wo]["err"]) for k in seeds]
            d9 = [np.percentile(by[k][w]["err"], 90) - np.percentile(by[k][wo]["err"], 90) for k in seeds]
            da = [by[k][w]["ap_fused"] - by[k][wo]["ap_fused"] for k in seeds]
            tests.append((w, wo, boot_ci(dm), wilcoxon_p(dm), boot_ci(d9), wilcoxon_p(d9), boot_ci(da), wilcoxon_p(da)))
        adj = holm([t[3] for t in tests] + [t[5] for t in tests] + [t[7] for t in tests]).reshape(3, -1).T
        for t, ad in zip(tests, adj):
            w, wo, cm, pm, c9, p9, ca, pa = t
            lines.append(f"| {w} | {wo} | {cm[0]:+.3f} ({cm[1]:+.3f} to {cm[2]:+.3f}) | {pm:.3g} | {c9[0]:+.3f} ({c9[1]:+.3f} to {c9[2]:+.3f}) | {p9:.3g} | "
                         f"{ca[0]:+.4f} ({ca[1]:+.4f} to {ca[2]:+.4f}) | {pa:.3g} | {ad[0]:.3g}, {ad[1]:.3g}, {ad[2]:.3g} |")
            summary[regime]["annealing"].append({"with": w, "without": wo, "median_err_change": cm, "p_median": pm, "p90_change": c9, "p_p90": p9,
                                                 "ap_change": ca, "p_ap": pa, "holm": [float(x) for x in ad]})
        lines.append("")
    text = "\n".join(lines)
    (out / "ablation_v2_summary.md").write_text(text); (out / "ablation_v2_summary.json").write_text(json.dumps(summary, indent=2))
    print(text)
    print(f"\nSaved {out / 'ablation_v2_summary.md'} and ablation_v2_summary.json. Paste the tables above into the chat, or send results.jsonl.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/drive/MyDrive/pulsevessel_runs/ablation_v3_safeguard")
    ap.add_argument("--repo", default="/content/PulseVessel")
    ap.add_argument("--clips", type=int, default=200)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--noise", type=float, default=0.2)
    ap.add_argument("--regimes", nargs="*", default=list(REGIMES))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    ensure_repo(a.repo)
    if not a.analyse_only:
        run_all(a)
    analyse(a)


if __name__ == "__main__":
    main()
