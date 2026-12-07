from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml


def main(argv=None):
    parser = argparse.ArgumentParser(description="Participant-disjoint EEG response synthesis benchmark")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("doctor"); p.add_argument("--cluster", action="store_true")
    p = sub.add_parser("fetch"); p.add_argument("dataset", choices=["sam40", "hci", "stroop", "rwanda"])
    p.add_argument("--root", default="data"); p.add_argument("--participants", nargs="*"); p.add_argument("--metadata-only", action="store_true"); p.add_argument("--extract", action="store_true")
    p = sub.add_parser("prepare"); p.add_argument("dataset", choices=["sam40", "hci"]); p.add_argument("--root", default="data"); p.add_argument("--max-windows", type=int, default=24); p.add_argument("--overrides")
    p = sub.add_parser("vet"); p.add_argument("data"); p.add_argument("--require", type=int, default=20)
    p = sub.add_parser("fixture"); p.add_argument("--out", default="data/fixture.npz")
    p = sub.add_parser("run"); p.add_argument("--data"); p.add_argument("--config"); p.add_argument("--out"); p.add_argument("--matrix"); p.add_argument("--index", type=int); p.add_argument("--allow-cpu", action="store_true"); p.add_argument("--pilot", action="store_true")
    p = sub.add_parser("matrix"); p.add_argument("--study", default="configs/study.yaml"); p.add_argument("--out", required=True); p.add_argument("--stage", choices=["pilot", "full"], default="pilot"); p.add_argument("--datasets", nargs="+")
    p = sub.add_parser("submit"); p.add_argument("--study", default="configs/study.yaml"); p.add_argument("--partition"); p.add_argument("--cpu-partition", default="cpu"); p.add_argument("--account"); p.add_argument("--stage", choices=["pilot", "full"], default="full"); p.add_argument("--concurrency", type=int, default=1); p.add_argument("--datasets", nargs="+")
    p = sub.add_parser("report"); p.add_argument("--root", default="runs"); p.add_argument("--out", default="runs/report")
    p = sub.add_parser("compose"); p.add_argument("runs", nargs="+"); p.add_argument("--delta", type=float, default=1e-5); p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    from .common import Cohort, write_json
    if args.command == "doctor":
        from .orchestrate import doctor
        result = doctor(args.cluster)
    elif args.command == "fetch":
        from .sources import fetch
        result = fetch(args.dataset, args.root, args.participants, args.metadata_only, args.extract)
    elif args.command == "prepare":
        from .ingest import prepare_hci, prepare_sam40
        output = Path(args.root)/"processed"/(args.dataset+".npz")
        if args.dataset == "sam40":
            c = prepare_sam40(Path(args.root)/"sam40"/"extracted", output, args.max_windows)
        else:
            overrides = yaml.safe_load(Path(args.overrides).read_text()) if args.overrides else None
            c = prepare_hci(Path(args.root)/"hci"/"raw", output, args.max_windows, overrides)
        result = {"out": str(output), "participants": len(set(c.participant)), "shape": list(c.x.shape)}
    elif args.command == "vet":
        from .ingest import vet
        result = vet(Cohort.load(args.data), Path(args.data).with_suffix(".vetting.json"), args.require)
        if result["participants"] < args.require:
            raise ValueError(f"Only {result['participants']} admitted participants; full-run gate requires {args.require}")
    elif args.command == "fixture":
        from .ingest import fixture
        result = {"out": args.out, "shape": list(fixture(args.out).x.shape), "origin": "synthetic_fixture"}
    elif args.command == "run":
        from .experiment import run
        if args.matrix:
            index = args.index if args.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
            rows = Path(args.matrix).read_text().splitlines()
            if not 0 <= index < len(rows):
                raise ValueError("Array index outside planned matrix")
            row = json.loads(rows[index])
            result = run(row["data"], row["config"], row["out"], args.allow_cpu, row["pilot"])
        else:
            if not args.config or not args.data or not args.out:
                parser.error("run requires --data, --config, --out (or --matrix)")
            result = run(args.data, yaml.safe_load(Path(args.config).read_text()), args.out, args.allow_cpu, args.pilot)
        result = {k: result[k] for k in ["status", "dataset", "device", "evidence_level", "fidelity", "privacy"]}
    elif args.command == "matrix":
        from .orchestrate import matrix
        result = matrix(args.study, args.out, args.stage, args.datasets)
    elif args.command == "submit":
        from .orchestrate import submit
        result = submit(args.study, args.partition, args.cpu_partition, args.stage, args.concurrency, args.account, args.datasets)
    elif args.command == "report":
        from .orchestrate import summarize
        result = summarize(args.root, args.out)
    else:
        from .experiment import compose
        result = compose(args.runs, args.delta); write_json(args.out, result)
    print(json.dumps(result, indent=2, default=str, allow_nan=False))


if __name__ == "__main__":
    main()
