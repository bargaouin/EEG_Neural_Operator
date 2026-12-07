import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from eeg_response.orchestrate import matrix, summarize
from eeg_response.sources import download


def test_resume_never_appends_server_200(tmp_path):
    content = b"the complete publisher file"
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(content)
        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        target = tmp_path/"file.bin"
        target.with_name("file.bin.part").write_bytes(b"partial")
        import hashlib
        download(f"http://127.0.0.1:{server.server_port}/file", target,
                 hashlib.sha256(content).hexdigest(), size=len(content))
        assert target.read_bytes() == content
    finally:
        server.shutdown(); thread.join(); server.server_close()


def test_registered_matrix_contains_matched_private_comparisons(tmp_path):
    plan = matrix("configs/study.yaml", tmp_path/"matrix.jsonl", "full")
    rows = [json.loads(x) for x in (tmp_path/"matrix.jsonl").read_text().splitlines()]
    assert plan["tasks"] == 510
    matches = [r for r in rows if r["config"]["epsilon"] == 3. and r["config"]["seed"] == 11 and r["config"]["fold"] == 0 and r["data"].endswith("sam40.npz")]
    assert {r["config"]["method"] for r in matches} == {"spectral_gaussian", "vae", "joint_psd_ddpm", "response_ddpm"}


def test_empty_report_does_not_fabricate_results(tmp_path):
    with pytest.raises(ValueError, match="No completed"):
        summarize(tmp_path, tmp_path/"report")


def test_slurm_pipeline_preserves_dependencies_and_receipts(tmp_path, monkeypatch):
    import eeg_response.orchestrate as orchestration
    (tmp_path/"slurm").mkdir(); (tmp_path/"slurm"/"worker.sbatch").write_text("#!/bin/bash\n")
    study = __import__('pathlib').Path("configs/study.yaml").resolve()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(orchestration, "doctor", lambda **_: {"partitions": ["cpu|up|none", "gpu-a100|up|gpu:1"]})
    calls = []
    def fake_sbatch(repo, script, arguments, partition, name, **kwargs):
        calls.append((script, kwargs))
        return str(100+len(calls)), ["MOCK_ONLY"]
    monkeypatch.setattr(orchestration, "sbatch", fake_sbatch)
    receipt = orchestration.submit(study, stage="full", datasets=["sam40"])
    assert [x[0] for x in calls] == ["prepare.sbatch", "worker.sbatch", "worker.sbatch", "report.sbatch"]
    assert calls[1][1]["dependency"] == "101"
    assert calls[2][1]["dependency"] == "102"
    assert calls[3][1]["dependency"] == "103"
    assert len(receipt["jobs"]) == 4
    assert json.loads((tmp_path/"runs"/"submission.json").read_text())["state"] == "submitted"
    with pytest.raises(ValueError, match="duplicate"):
        orchestration.submit(study, stage="full", datasets=["sam40"])


def test_native_hci_stream_orientations_agree(tmp_path):
    import numpy as np
    from eeg_response.ingest import read_hci_streams
    data = np.random.default_rng(2).normal(size=(74, 100))
    data[0] = np.arange(100)/250
    data[73] = 0
    a, b = tmp_path/"rows.csv", tmp_path/"columns.csv"
    np.savetxt(a, data, delimiter=","); np.savetxt(b, data.T, delimiter=",")
    one, two = read_hci_streams(a), read_hci_streams(b)
    for x, y in zip(one, two): np.testing.assert_array_equal(x, y)


def test_completed_partial_download_can_finalize_without_network(tmp_path):
    import hashlib
    content = b"already fully received"
    target = tmp_path/"source.bin"
    target.with_name("source.bin.part").write_bytes(content)
    download("https://invalid.invalid/no-network-needed", target, hashlib.sha256(content).hexdigest(), size=len(content))
    assert target.read_bytes() == content


def test_private_checkpoint_resumes_and_rejects_different_data(tmp_path):
    import numpy as np
    import torch
    from eeg_response.experiment import train_neural
    from eeg_response.ingest import fixture
    from eeg_response.common import participant_split
    torch.set_num_threads(1)
    cohort = fixture(tmp_path/"fixture.npz")
    _, indexes = participant_split(cohort, 0, 5, 11)
    config = dict(method="response_ddpm", epsilon=8., delta=1e-5, steps=2, width=8, diffusion_steps=8, seed=11, participants_per_step=2, windows_per_participant_step=1)
    folder = tmp_path/"run"; folder.mkdir()
    model, privacy = train_neural(cohort, indexes["train"], config, folder, "cpu")
    state = {k: v.clone() for k, v in model.state_dict().items()}
    resumed, ledger = train_neural(cohort, indexes["train"], config, folder, "cpu")
    assert privacy["epsilon"] == ledger["epsilon"]
    for key, value in resumed.state_dict().items(): assert torch.equal(state[key], value)
    cohort.x[indexes["train"][0], 0, 0, 0] += .1
    with pytest.raises(ValueError, match="training data"):
        train_neural(cohort, indexes["train"], config, folder, "cpu")
