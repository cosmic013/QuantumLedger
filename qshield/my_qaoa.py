"""Stage 7 QAOA on a real IBM quantum computer, shown in the terminal (not in the UI).

Question: which systems cut over to post-quantum crypto this week? Maximise risk removed,
total effort <= capacity, dependencies first. This is the pipeline's own problem: the QUBO comes
from qaoa/qubo.py built on out/schedule.json, so the numbers match stage 7 exactly.

Run from qshield/:
  python my_qaoa.py                  local simulator (free, no account, no noise)
  python my_qaoa.py --dry-run        compile for IBM Fez offline: depth + two-qubit gates; submits nothing
  python my_qaoa.py --submit         send ONE job to real IBM hardware, print + save the job ID, exit
  python my_qaoa.py --fetch JOB_ID   get the finished result later, print the summary, save it
  python my_qaoa.py --ibm            submit and wait (= --submit then --fetch)
Options: --p 1 (default) | --shots 4096 | --backend ibm_fez (default: least busy) | --schedule PATH

Credentials never live in code or git: $IBM_QUANTUM_TOKEN (+ optional $IBM_QUANTUM_INSTANCE) if set,
otherwise the account saved once with QiskitRuntimeService.save_account(...).

No quantum advantage is claimed: 10 assets = 1,024 possible plans, brute force is instant.
Hardware noise is expected to keep results close to random guessing at this circuit size.
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qaoa import ibm_run, local_sim
from qaoa.qubo import WaveQUBO, build, exact_optimum

REPO = Path(__file__).resolve().parent
OUT = REPO / "out"
RUNS_DIR = REPO / "data" / "ibm_runs"
RECORDED = REPO / "data" / "real_ibm_qaoa"  # the schedule behind the recorded ibm_fez run
TOKEN_ENV, INSTANCE_ENV = "IBM_QUANTUM_TOKEN", "IBM_QUANTUM_INSTANCE"
JOB_TAGS = ["quantumledger", "stage7-qaoa"]  # shown on the IBM Quantum dashboard
LABEL = "Live hardware demo run (my_qaoa.py). No quantum advantage claimed."
TOL = 1e-9


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- the problem
def load_problem(schedule_path: Path | None):
    """Pipeline QUBO for the configured week. Falls back to the recorded schedule if out/ is empty."""
    if schedule_path is None:
        schedule_path = OUT / "schedule.json"
        if not schedule_path.exists():
            print(f"(no {schedule_path.relative_to(REPO)}; using the recorded schedule in data/real_ibm_qaoa)")
            schedule_path = RECORDED / "schedule.json"
    cfg_path = RECORDED / "qaoa_config.json" if schedule_path.parent == RECORDED else REPO / "config" / "qaoa.json"
    q = build(json.loads(schedule_path.read_text()), json.loads(cfg_path.read_text()))
    return q, json.loads(cfg_path.read_text()), schedule_path


def snapshot(q: WaveQUBO, exact: dict, source: Path) -> dict:
    """Everything needed to score counts later, stored inside each job record."""
    try:
        src = str(source.resolve().relative_to(REPO))
    except ValueError:
        src = str(source)
    return {"source": src, "week": q.week, "assets": q.assets, "values": q.values, "weights": q.weights,
            "capacity": q.capacity, "weight_scale": q.weight_scale, "dependencies": [list(d) for d in q.deps],
            "slack_bits": q.slack_bits, "A": q.A, "B": q.B, "exact": exact}


def qubo_from_snapshot(s: dict) -> WaveQUBO:
    n = len(s["assets"]) + s["slack_bits"]  # energies are not needed to score samples
    return WaveQUBO(s["week"], s["assets"], s["values"], s["weights"], s["capacity"], s["weight_scale"],
                    [tuple(d) for d in s["dependencies"]], s["slack_bits"], s["A"], s["B"], np.zeros(n), {}, 0.0)


def angles(q: WaveQUBO, cfg: dict, p: int) -> dict:
    """Optimise the QAOA angles on the free local simulator (same optimiser as stage 7)."""
    opt = local_sim.optimise(q.energies(), p, cfg["restarts"], cfg["seed"], cfg["cobyla_maxiter"])
    return {"p": p, "gammas": opt["gammas"], "betas": opt["betas"], "energy_scale": opt["energy_scale"]}


def circuit(q: WaveQUBO, a: dict):
    return ibm_run.build_qiskit_circuit(q, a["gammas"], a["betas"], a["energy_scale"], measure=True)


# ---------------------------------------------------------------- scoring
def why_invalid(q: WaveQUBO, x) -> str | None:
    if sum(w * b for w, b in zip(q.weights, x)) > q.capacity:
        return "over budget"
    for i, j in q.deps:
        if x[i] and not x[j]:
            return f"needs {q.assets[j]} first"
    return None


def random_baseline(q: WaveQUBO, exact: dict) -> dict:
    """Exact odds for uniform random guessing over all 2^m plans (slack bits do not change plans)."""
    feas = best = 0
    for idx in range(2**q.m):
        x = [(idx >> k) & 1 for k in range(q.m)]
        if q.feasible(x):
            feas += 1
            best += abs(q.objective(x) - exact["objective"]) < TOL
    return {"plans": 2**q.m, "valid_fraction": feas / 2**q.m, "best_fraction": best / 2**q.m}


def score(q: WaveQUBO, counts: dict, exact: dict) -> dict:
    shots = sum(counts.values())
    plans: dict[tuple, int] = {}
    for s, c in counts.items():
        x = tuple(q.bits_from_bitstring(s)[: q.m])
        plans[x] = plans.get(x, 0) + c
    valid = best = 0
    top = []
    for x, c in sorted(plans.items(), key=lambda kv: (-kv[1], kv[0])):
        bad = why_invalid(q, x)
        is_best = bad is None and abs(q.objective(x) - exact["objective"]) < TOL
        valid += c if bad is None else 0
        best += c if is_best else 0
        if len(top) < 5:
            top.append({"shots": c, "plan": [a for a, b in zip(q.assets, x) if b], "risk_removed": -q.objective(x),
                        "valid": bad is None, "why_not": bad, "exact_best": is_best,
                        "asset_bits": "".join(str(b) for b in reversed(x))})
        elif is_best:  # always show the exact best plan, even if it is rare
            top.append({"shots": c, "plan": [a for a, b in zip(q.assets, x) if b], "risk_removed": -q.objective(x),
                        "valid": True, "why_not": None, "exact_best": True,
                        "asset_bits": "".join(str(b) for b in reversed(x))})
    if not any(t["exact_best"] for t in top):
        top.append({"shots": 0, "plan": exact["assets"], "risk_removed": -exact["objective"], "valid": True,
                    "why_not": None, "exact_best": True, "asset_bits": None})
    rnd = random_baseline(q, exact)
    tilt = tilted_baseline(q, exact, plans, shots)
    z_rnd, z_tilt = zscore(best, shots, rnd["best_fraction"]), zscore(best, shots, tilt["best_fraction"])
    if z_rnd > 3 and z_tilt > 3:
        verdict = "above both baselines"
    elif z_rnd > 3:
        verdict = "above random guessing, but tilted coins do about as well (no effect beyond qubits leaning to 0)"
    elif z_rnd < -3:
        verdict = "below random guessing (hardware noise)"
    else:
        verdict = "within noise of random guessing"
    p0 = rnd["best_fraction"]
    return {"shots": shots, "valid_shots": valid, "valid_fraction": valid / shots, "best_shots": best,
            "best_fraction": best / shots, "random": rnd, "tilted": tilt,
            "vs_random_x": (best / shots) / p0 if p0 else None, "z_vs_random": z_rnd, "z_vs_tilted": z_tilt,
            "verdict": verdict, "distinct_plans": len(plans), "top_plans": top}


def zscore(k: int, n: int, p0: float) -> float:
    return (k - n * p0) / math.sqrt(n * p0 * (1 - p0)) if 0 < p0 < 1 else 0.0


def tilted_baseline(q: WaveQUBO, exact: dict, plans: dict, shots: int) -> dict:
    """Independent coin per system, each tilted to the share of 1s this run measured on that qubit.

    Honest control: real qubits drift towards 0, and "mostly 0s" means small plans, which are more
    often valid here. If tilted coins match the run, the run shows no effect beyond that tilt.
    """
    ones = np.zeros(q.m)
    for x, c in plans.items():
        ones += np.asarray(x, float) * c
    pk = ones / shots
    feas = best = 0.0
    for idx in range(2**q.m):
        x = [(idx >> k) & 1 for k in range(q.m)]
        if q.feasible(x):
            pr = float(np.prod([pk[k] if x[k] else 1 - pk[k] for k in range(q.m)]))
            feas += pr
            best += pr if abs(q.objective(x) - exact["objective"]) < TOL else 0.0
    return {"valid_fraction": feas, "best_fraction": best, "share_of_ones": pk.round(4).tolist()}


# ---------------------------------------------------------------- output
def plan_text(plan) -> str:
    return " + ".join(plan) if plan else "(nothing)"


def print_summary(q: WaveQUBO, exact: dict, m: dict, meta: dict) -> None:
    line = "=" * 70
    rnd = m["random"]
    print(f"\n{line}\n QuantumLedger · Stage 7 · QAOA on {meta['where']}\n{line}")
    print(f" Question   Which of {q.m} systems cut over to post-quantum crypto in week {q.week}?")
    print(f"            (effort budget {q.capacity / q.weight_scale:g}, dependencies must go first)")
    print(f" Backend    {meta['backend']}")
    if meta.get("job_id"):
        print(f" Job ID     {meta['job_id']}   <- same ID on the IBM Quantum dashboard")
    print(f" Circuit    {q.n} qubits, p={meta['p']}, depth {meta.get('depth', 'n/a')}, "
          f"{meta.get('two_qubit_gates', 'n/a')} two-qubit gates{meta.get('circuit_note', '')}")
    qpu = f"   (QPU time {meta['qpu_seconds']} s)" if meta.get("qpu_seconds") is not None else ""
    print(f" Shots      {m['shots']}{qpu}")
    if meta.get("finished_at"):
        print(f" Finished   {meta['finished_at']}")
    print(f"\n Exact best plan (brute force over all {rnd['plans']:,} plans):")
    print(f"            {plan_text(exact['assets'])}   risk removed {-exact['objective']:.3f}")
    tilt = m["tilted"]
    print(f"\n {'':18}{'this run':>17}{'random guessing':>18}{'tilted coins*':>15}")
    print(f" {'Valid plans':18}{m['valid_fraction']:>9.1%} ({m['valid_shots']:>5}){rnd['valid_fraction']:>18.1%}"
          f"{tilt['valid_fraction']:>15.1%}")
    print(f" {'Exact best plan':18}{m['best_fraction']:>9.1%} ({m['best_shots']:>5}){rnd['best_fraction']:>18.1%}"
          f"{tilt['best_fraction']:>15.1%}")
    print(" * coin flips leaning towards 0 exactly as much as this run's qubits did")
    if m["vs_random_x"] is not None:
        print(f" -> exact best plan: {m['vs_random_x']:.1f}x the random-guessing rate; {m['verdict']}")
    print("\n Most-measured plans")
    print(f" {'shots':>6}  {'plan':36} {'risk':>6}  valid?")
    for t in m["top_plans"]:
        ok = "yes" if t["valid"] else f"no, {t['why_not']}"
        mark = "   <- exact best" if t["exact_best"] else ""
        print(f" {t['shots']:>6}  {plan_text(t['plan'])[:36]:36} {t['risk_removed']:>6.3f}  {ok}{mark}")
    print("\n Honest note: a laptop solves this exactly in milliseconds. This shows the pipeline's real")
    print(f" problem running end to end {meta.get('honest', 'on quantum hardware')}. It is not a quantum advantage.")
    print(line)


# ---------------------------------------------------------------- records
def record_path(job_id: str, runs_dir: Path = RUNS_DIR) -> Path:
    return runs_dir / f"{job_id}.json"


def save_record(rec: dict, runs_dir: Path = RUNS_DIR) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = record_path(rec["job_id"], runs_dir)
    path.write_text(json.dumps(rec, indent=1))
    return path


def live_entry(rec: dict) -> dict:
    m = rec["metrics"]
    return {"label": LABEL, "job_id": rec["job_id"], "backend": rec["backend"], "p": rec["p"], "shots": m["shots"],
            "submitted_at": rec.get("submitted_at"), "finished_at": rec.get("finished_at"), "saved_at": rec["saved_at"],
            "qpu_seconds": rec.get("qpu_seconds"), "transpiled_depth": rec.get("circuit", {}).get("transpiled_depth"),
            "two_qubit_gates": rec.get("circuit", {}).get("two_qubit_gates"),
            "valid_fraction": m["valid_fraction"], "best_fraction": m["best_fraction"],
            "random_valid_fraction": m["random"]["valid_fraction"], "random_best_fraction": m["random"]["best_fraction"],
            "record": f"data/ibm_runs/{rec['job_id']}.json"}


def attach_to_results(rec: dict, out_dir: Path = OUT) -> list[str]:
    """Add the run to qaoa.ibm.live_runs in out/qaoa.json and out/results.json (schema-checked).

    qaoa.json is updated too, so the entry survives the next `contracts.assemble`. Skipped (with a
    message) if the files are missing or describe a different week/asset set than the job scored.
    """
    notes, entry, prob = [], live_entry(rec), rec["problem"]

    def matches(section) -> bool:
        p = (section or {}).get("problem", {})
        return p.get("week") == prob["week"] and p.get("assets") == prob["assets"] and p.get("capacity") == prob["capacity"]

    def add(section: dict) -> None:
        ibm = section.setdefault("ibm", {"requested": False})
        ibm["live_runs"] = [r for r in ibm.get("live_runs", []) if r.get("job_id") != entry["job_id"]] + [entry]

    qpath, rpath = out_dir / "qaoa.json", out_dir / "results.json"
    if qpath.exists():
        doc = json.loads(qpath.read_text())
        if matches(doc):
            add(doc)
            qpath.write_text(json.dumps(doc, indent=1))
            notes.append(f"added to {qpath.name}")
        else:
            notes.append(f"{qpath.name} describes a different problem; not attached")
    if rpath.exists():
        doc = json.loads(rpath.read_text())
        if matches(doc.get("qaoa")):
            add(doc["qaoa"])
            try:
                from contracts import validate

                validate("results", doc)
            except Exception as exc:  # never write a results.json that breaks the contract
                notes.append(f"{rpath.name} left unchanged ({type(exc).__name__})")
            else:
                rpath.write_text(json.dumps(doc, indent=1))
                notes.append(f"added to {rpath.name} (schema check passed)")
        else:
            notes.append(f"{rpath.name} has no matching qaoa section; not attached")
    return notes


# ---------------------------------------------------------------- IBM
def service():
    from qiskit_ibm_runtime import QiskitRuntimeService

    ibm_run.use_os_trust_store()
    token = os.environ.get(TOKEN_ENV)
    try:
        if token:  # never printed or written anywhere
            return QiskitRuntimeService(channel="ibm_quantum_platform", token=token,
                                        instance=os.environ.get(INSTANCE_ENV) or None)
        return QiskitRuntimeService()  # account saved once with save_account(...)
    except Exception as exc:
        raise SystemExit(f"Could not open your IBM Quantum account ({type(exc).__name__}). Either export "
                         f"{TOKEN_ENV} or save the account once (both shown in .env.example).") from None


def refuse_if_forbidden() -> None:
    if os.environ.get("QSHIELD_FORBID_PLATFORM") == "1":  # set by pytest and run_demo.sh
        raise SystemExit("QSHIELD_FORBID_PLATFORM=1: hardware submissions are disabled here")


def submit(q, cfg, src, args, runs_dir: Path = RUNS_DIR):
    refuse_if_forbidden()
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import SamplerV2

    exact = exact_optimum(q)
    print(f"Optimising angles for p={args.p} on the local simulator ...", flush=True)
    a = angles(q, cfg, args.p)
    svc = service()
    backend = svc.backend(args.backend) if args.backend else svc.least_busy(operational=True, simulator=False,
                                                                              min_num_qubits=q.n)
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend,
                                      seed_transpiler=cfg["ibm"]["seed_transpiler"])
    isa = pm.run(circuit(q, a))
    stats = ibm_run.circuit_stats(isa)
    sampler = SamplerV2(mode=backend)
    sampler.options.environment.job_tags = JOB_TAGS
    print(f"Submitting 1 IBM Quantum job to {backend.name} ({args.shots} shots) ...", flush=True)
    job = sampler.run([isa], shots=args.shots)
    rec = {"status": "submitted", "job_id": job.job_id(), "backend": backend.name, "hardware": True,
           "submitted_at": now(), "p": args.p, "shots_requested": args.shots, "job_tags": JOB_TAGS,
           "angles": a, "circuit": stats, "problem": snapshot(q, exact, src), "label": LABEL}
    path = save_record(rec, runs_dir)
    print(f"\n  Backend   {rec['backend']}\n  Job ID    {rec['job_id']}\n  Circuit   depth {stats['transpiled_depth']}, "
          f"{stats['two_qubit_gates']} two-qubit gates\n  Saved     {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")
    print(f"\n  Later:    python my_qaoa.py --fetch {rec['job_id']}")
    print("  Dashboard: IBM Quantum Platform -> Workloads (tags: " + ", ".join(JOB_TAGS) + ")")
    return job, rec


def job_status(job) -> str:
    s = job.status()
    return str(getattr(s, "name", s))


def finish(job, rec: dict | None, q_fallback=None, src=None, runs_dir: Path = RUNS_DIR, out_dir: Path = OUT) -> int:
    """Score a finished job, print the summary, save the record, attach it to results. Exit code."""
    status = job_status(job)
    if status != "DONE":
        print(f"Job {job.job_id()} is {status}. Not finished yet: run --fetch again later.")
        if status in ("ERROR", "CANCELLED"):
            print(f"Reason: {job.error_message()}")
        return 2
    if rec is None:  # job submitted elsewhere: score against the current pipeline problem, and say so
        print("(no submission record for this job; scoring it against the current pipeline problem)")
        exact = exact_optimum(q_fallback)
        rec = {"job_id": job.job_id(), "hardware": True, "p": None, "circuit": {}, "label": LABEL,
               "problem": snapshot(q_fallback, exact, src)}
        try:
            rec["backend"] = job.backend().name
        except Exception:
            rec["backend"] = "unknown"
    counts = job.result()[0].data.meas.get_counts()
    q = qubo_from_snapshot(rec["problem"])
    exact = rec["problem"]["exact"]
    m = score(q, counts, exact)
    try:
        rec["qpu_seconds"] = job.usage()
    except Exception:
        rec["qpu_seconds"] = None
    try:
        rec["finished_at"] = str(job.metrics()["timestamps"]["finished"])
    except Exception:
        rec["finished_at"] = None
    rec.update(status="completed", saved_at=now(), counts={str(k): int(v) for k, v in counts.items()}, metrics=m)
    path = save_record(rec, runs_dir)
    c = rec.get("circuit", {})
    print_summary(q, exact, m, {"where": "a REAL IBM quantum computer", "backend": f"{rec['backend']}  (real hardware)",
                                "job_id": rec["job_id"], "p": rec.get("p") or "?", "depth": c.get("transpiled_depth", "n/a"),
                                "two_qubit_gates": c.get("two_qubit_gates", "n/a"), "qpu_seconds": rec["qpu_seconds"],
                                "finished_at": rec["finished_at"]})
    print(f" Saved      {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")
    for note in attach_to_results(rec, out_dir):
        print(f" Results    {note}")
    return 0


def fetch(job_id: str, q, src, wait: bool = False) -> int:
    job = service().job(job_id)
    rp = record_path(job_id)
    rec = json.loads(rp.read_text()) if rp.exists() else None
    if wait:
        print(f"Waiting for job {job_id} (Ctrl-C is safe: fetch later with --fetch {job_id}) ...", flush=True)
        try:
            job.wait_for_final_state()
        except KeyboardInterrupt:
            print(f"\nStopped waiting. The job keeps running on IBM. Later: python my_qaoa.py --fetch {job_id}")
            return 2
    return finish(job, rec, q, src)


# ---------------------------------------------------------------- local + dry run
def run_local(q, cfg, args) -> dict:
    from qiskit.primitives import StatevectorSampler

    exact = exact_optimum(q)
    a = angles(q, cfg, args.p)
    qc = circuit(q, a)
    counts = StatevectorSampler(seed=cfg["seed"]).run([qc], shots=args.shots).result()[0].data.meas.get_counts()
    m = score(q, counts, exact)
    stats = ibm_run.circuit_stats(qc)
    print_summary(q, exact, m, {"where": "the local simulator (free, no noise)", "backend": "Qiskit StatevectorSampler (local)",
                                "p": args.p, "depth": stats["transpiled_depth"], "two_qubit_gates": stats["two_qubit_gates"],
                                "circuit_note": " (before compiling for hardware)",
                                "honest": "in a noise-free simulation"})
    return m


def dry_run(q, cfg, args) -> dict:
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeFez

    a = angles(q, cfg, args.p)
    pm = generate_preset_pass_manager(optimization_level=3, backend=FakeFez(), seed_transpiler=cfg["ibm"]["seed_transpiler"])
    stats = ibm_run.circuit_stats(pm.run(circuit(q, a)))
    print(f"Dry run (offline, nothing submitted): {q.n} qubits, p={args.p} compiled for a FakeFez snapshot -> "
          f"depth {stats['transpiled_depth']}, {stats['two_qubit_gates']} two-qubit gates")
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Stage 7 QAOA: local simulator or real IBM hardware")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--ibm", action="store_true", help="submit to real IBM hardware and wait for the result")
    mode.add_argument("--submit", action="store_true", help="submit to real IBM hardware, print the job ID, exit")
    mode.add_argument("--fetch", metavar="JOB_ID", help="retrieve a finished IBM job and print the summary")
    mode.add_argument("--dry-run", action="store_true", help="compile for IBM Fez offline; submits nothing")
    ap.add_argument("--p", type=int, default=1, help="QAOA layers (default 1; p=2 doubles the two-qubit gates)")
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--backend", default=None, help="IBM backend name (default: least busy real device)")
    ap.add_argument("--schedule", type=Path, default=None, help="default out/schedule.json")
    args = ap.parse_args(argv)
    if args.p < 1:
        ap.error("--p must be >= 1")

    q, cfg, src = load_problem(args.schedule)
    if args.fetch:
        return fetch(args.fetch, q, src)
    if args.dry_run:
        dry_run(q, cfg, args)
        return 0
    if args.submit or args.ibm:
        job, _ = submit(q, cfg, src, args)
        return fetch(job.job_id(), q, src, wait=True) if args.ibm else 0
    run_local(q, cfg, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
