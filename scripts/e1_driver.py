import argparse, importlib.util, json, secrets, statistics, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--out-dir", type=Path, required=True)
ap.add_argument("--skip-common", action="store_true")
ap.add_argument("bench_args", nargs=argparse.REMAINDER)
a = ap.parse_args()
bench_args = [x for x in a.bench_args if x != "--"]
repo = Path(a.repo)
sys.path.insert(0, str(repo / "src"))

from vmask_exp.protocol import pipeline
from vmask_exp.protocol import prio_snip_reference as ref
from vmask_exp.protocol.config import profile_p80, profile_p100

spec = importlib.util.spec_from_file_location("bench_native", repo / "scripts" / "benchmark_native_scalability.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

CALLS = []
_orig = pipeline.verify_full


def _hooked(*args, **kwargs):
    m = _orig(*args, **kwargs)
    CALLS.append({
        "call_index": len(CALLS),
        "total_seconds": m.total_seconds,
        "challenge_seconds": m.challenge_seconds,
        "public_weight_seconds": m.public_weight_seconds,
        "d_e_opening_seconds": m.d_e_opening_seconds,
        "residual_reconstruction_seconds": m.residual_reconstruction_seconds,
        "verifiers": [{"committee_id": t.committee_id, "phase_one_seconds": t.phase_one_seconds,
                       "phase_two_seconds": t.phase_two_seconds, "local_seconds": t.total_seconds}
                      for t in m.verifier_timings],
        "serial_committee_work_seconds": m.serial_committee_work_seconds,
        "repo_critical_path_estimate_seconds": m.parallel_critical_path_estimate_seconds,
    })

    try:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        (a.out_dir / "per_verifier_timings.json").write_text(json.dumps(CALLS, indent=2))
    except OSError:
        pass
    return m


pipeline.verify_full = _hooked
sys.argv = ["benchmark_native_scalability.py"] + bench_args
rc = bench.main()

a.out_dir.mkdir(parents=True, exist_ok=True)
(a.out_dir / "per_verifier_timings.json").write_text(json.dumps(CALLS, indent=2))
print(f"per_verifier_timings.json written ({len(CALLS)} verify_full calls)", flush=True)

if not a.skip_common:

    p = argparse.ArgumentParser()
    p.add_argument("--profile"); p.add_argument("--dimension", type=int)
    for k in ("--clients", "--max-clients", "--committee-size", "--threshold", "--kappa", "--repetitions", "--warmups", "--seed-base"):
        p.add_argument(k, type=int)
    p.add_argument("--output")
    pa, _ = p.parse_known_args(bench_args)
    cfg = (profile_p80 if pa.profile == "P80" else profile_p100)(
        committee_size=pa.committee_size or 5, threshold=pa.threshold or 3, kappa=pa.kappa or 2)
    d, q = pa.dimension, cfg.field_modulus
    ids = (11, 22, 33, 44, 55)
    stmt = ref.PrioStatement("common", "common", ids, (44, 11, 33), 0, tuple([0] * d))
    t = time.perf_counter(); circuit, layout = ref.build_vmask_circuit(cfg, stmt); build_s = time.perf_counter() - t
    g = circuit.multiplication_count
    del circuit
    import random
    rng = random.Random(1)
    rv = lambda n: tuple(rng.randrange(q) for _ in range(n))
    ps = ref.parse_proof_share(rv(2 * g + 6), g)
    pkt = ref.PrioPacket(44, 4, rv(d), rv(len(layout.non_z_indices)), ps, secrets.token_bytes(32))
    digest = ref.statement_digest(stmt)
    t = time.perf_counter(); ref.commit_packet(digest, pkt, q); commit_s = time.perf_counter() - t
    common = {"note": "measured after the benchmark, same-size synthetic packet; these costs are NOT inside the repo's per-verifier phase times or critical-path estimate",
              "dimension": d, "circuit_construction_seconds": build_s, "packet_opening_check_seconds": commit_s}

    if CALLS:
        locals_ = [v["local_seconds"] for c in CALLS for v in c["verifiers"]]
        shared = statistics.median(c["challenge_seconds"] + c["public_weight_seconds"] for c in CALLS)
        common["median_verifier_phase_one_plus_two_seconds"] = statistics.median(locals_)
        common["median_challenge_plus_public_weights_seconds"] = shared
        common["local_check_per_verifier_seconds_incl_common_work"] = (
            statistics.median(locals_) + shared + build_s + commit_s)
    (a.out_dir / "replicated_common_work.json").write_text(json.dumps(common, indent=2))
    print(json.dumps(common, indent=2), flush=True)
sys.exit(rc or 0)
