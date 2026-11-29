"""my_qaoa.py (stage 7 hardware demo script). Runs without an IBM key and never contacts IBM.

The hardware path is exercised with a fake job object carrying the counts of the recorded ibm_fez run.
"""

import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import my_qaoa as M
from qaoa.qubo import exact_optimum

pytest.importorskip("qiskit")

REPO = Path(__file__).resolve().parent.parent
RECORDED_JOB = REPO / "data" / "real_ibm_qaoa" / "jobs" / "ibm_p1.json"


@pytest.fixture(scope="module")
def problem():
    q, cfg, src = M.load_problem(M.RECORDED / "schedule.json")
    return q, cfg, src, exact_optimum(q)


def fake_job(job_id, counts, backend="ibm_fez", status="DONE"):
    pub = SimpleNamespace(data=SimpleNamespace(meas=SimpleNamespace(get_counts=lambda: counts)))
    return SimpleNamespace(job_id=lambda: job_id, status=lambda: status, result=lambda: [pub], usage=lambda: 3,
                           metrics=lambda: {"timestamps": {"finished": "2026-10-29T17:07:44Z"}},
                           backend=lambda: SimpleNamespace(name=backend), error_message=lambda: None)


def test_uses_the_pipeline_problem(problem):
    q, _, _, exact = problem
    recorded = json.loads((M.RECORDED / "problem.json").read_text())
    assert q.assets == recorded["problem"]["assets"] and q.capacity == recorded["problem"]["capacity"]
    assert q.n == 14 and exact["assets"] == recorded["exact"]["assets"] == ["backup", "statements"]


def test_scoring_matches_the_pipeline_metrics_on_recorded_hardware_counts(problem):
    q, _, _, exact = problem
    rec = json.loads(RECORDED_JOB.read_text())
    m = M.score(q, rec["counts"], exact)
    pipeline = json.loads((M.RECORDED / "metrics.json").read_text())["ibm"]["1"]
    assert m["valid_fraction"] == pytest.approx(pipeline["feasible_fraction"])
    assert m["best_fraction"] == pytest.approx(pipeline["p_optimal_assets"])
    assert m["random"]["plans"] == 1024
    assert m["tilted"]["valid_fraction"] > m["random"]["valid_fraction"]  # the honest control is reported
    assert any(t["exact_best"] for t in m["top_plans"])


def test_local_run_end_to_end(problem, capsys):
    q, cfg, _, exact = problem
    m = M.run_local(q, cfg, SimpleNamespace(p=1, shots=512))
    out = capsys.readouterr().out
    assert "backup + statements" in out and "not a quantum advantage" in out
    assert 0 < m["valid_fraction"] <= 1 and m["shots"] == 512


def test_fetch_saves_record_and_attaches_to_results(problem, tmp_path, capsys, monkeypatch):
    q, _, src, exact = problem
    monkeypatch.setenv(M.TOKEN_ENV, "NOT-A-REAL-TOKEN-123")
    out_dir = tmp_path / "out"
    with tarfile.open(REPO / "demo-snapshot.tar.gz") as tar:  # the real recorded results.json
        for name in ("out/qaoa.json", "out/results.json"):
            tar.extract(name, tmp_path, filter="data")
    rec_hw = json.loads(RECORDED_JOB.read_text())
    record = {"status": "submitted", "job_id": "testjob123", "backend": "ibm_fez", "p": 1,
              "submitted_at": "2026-10-29T17:00:00Z", "circuit": {k: rec_hw[k] for k in ("transpiled_depth", "two_qubit_gates")},
              "problem": M.snapshot(q, exact, src)}
    M.save_record(record, tmp_path / "runs")

    rc = M.finish(fake_job("testjob123", rec_hw["counts"]), record, runs_dir=tmp_path / "runs", out_dir=out_dir)
    assert rc == 0
    out = capsys.readouterr().out
    assert "testjob123" in out and "ibm_fez" in out and "337 two-qubit gates" in out and "exact best" in out

    saved = (tmp_path / "runs" / "testjob123.json").read_text()
    assert "NOT-A-REAL-TOKEN" not in saved
    saved = json.loads(saved)
    assert saved["status"] == "completed" and saved["qpu_seconds"] == 3 and saved["counts"] == rec_hw["counts"]

    results = json.loads((out_dir / "results.json").read_text())
    live = results["qaoa"]["ibm"]["live_runs"]
    assert [r["job_id"] for r in live] == ["testjob123"] and live[0]["backend"] == "ibm_fez"
    from contracts import validate

    validate("results", results)  # still matches contracts/results.schema.json
    assert json.loads((out_dir / "qaoa.json").read_text())["ibm"]["live_runs"][0]["job_id"] == "testjob123"

    M.finish(fake_job("testjob123", rec_hw["counts"]), saved, runs_dir=tmp_path / "runs", out_dir=out_dir)
    assert len(json.loads((out_dir / "results.json").read_text())["qaoa"]["ibm"]["live_runs"]) == 1  # no duplicates


def test_fetch_of_unfinished_job_returns_2(problem, tmp_path, capsys):
    rc = M.finish(fake_job("q1", {}, status="QUEUED"), None, runs_dir=tmp_path, out_dir=tmp_path)
    assert rc == 2 and "QUEUED" in capsys.readouterr().out and not list(tmp_path.iterdir())


def test_submit_is_refused_under_pytest(problem):
    q, cfg, src, _ = problem
    with pytest.raises(SystemExit, match="disabled"):  # conftest sets QSHIELD_FORBID_PLATFORM=1
        M.submit(q, cfg, src, SimpleNamespace(p=1, shots=16, backend=None))


def test_no_secrets_in_the_script():
    text = (REPO / "my_qaoa.py").read_text()
    assert "save_account(" not in text.replace("save_account(...)", "")  # only mentioned in docs, never called with a key
    assert "token=token" in text and 'os.environ.get(TOKEN_ENV)' in text
