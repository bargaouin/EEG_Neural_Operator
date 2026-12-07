#!/usr/bin/env python3
"""Recover the EEG HCI timeout without rerunning SAM40 or changing the study.

Run in the Athena VS Code terminal, from eeg-response-bench:
    python resume_eeg_hci.py --resume
Inspect only (no scheduler mutations):
    python resume_eeg_hci.py
Self-tests (no Slurm or third-party dependencies):
    python resume_eeg_hci.py --self-test

Verified files and .part downloads are reused by the existing downloader.
The script clones the accepted original Slurm commands, gives ONLY the HCI
download/audit eight hours, and replaces its failed downstream dependency chain.
It cancels only the three obsolete PENDING HCI/report jobs after all replacements
have been accepted. Original data, model code, SAM40 jobs/results, and the original
submission receipt are never removed or overwritten.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile


def command(args, check=True):
    p = subprocess.run(args, text=True, capture_output=True)
    if check and p.returncode:
        raise RuntimeError(f"Command failed: {' '.join(args)}\n{p.stderr.strip()}")
    return p


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2)
        temp = stream.name
    os.replace(temp, path)


def option(args, name, value):
    """Change an option without constructing shell code or changing script arguments."""
    args = list(args)
    if name in args:
        i = args.index(name)
        if value is None:
            del args[i:i+2]
        else:
            args[i+1] = str(value)
    elif value is not None:
        args[1:1] = [name, str(value)]
    return args


def value(args, name):
    if name not in args:
        return None
    return args[args.index(name)+1]


def duration_seconds(text):
    if text.upper() in {'UNLIMITED', 'INFINITE'}:
        return math.inf
    days = 0
    if '-' in text:
        d, text = text.split('-', 1)
        days = int(d)
    numbers = list(map(int, text.split(':')))
    if len(numbers) == 3:
        seconds = numbers[0]*3600+numbers[1]*60+numbers[2]
    elif len(numbers) == 2:
        seconds = numbers[0]*60+numbers[1]
    elif len(numbers) == 1:
        seconds = numbers[0]*60
    else:
        raise ValueError(f'Cannot parse Slurm time {text}')
    return days*86400+seconds


def required_jobs(manifest, repo):
    wanted = [('hci', 'download_vet'), ('hci', 'pilot_array'), ('hci', 'full_array'), ('all', 'report')]
    selected = []
    for dataset, kind in wanted:
        found = [j for j in manifest['jobs'] if j['dataset'] == dataset and j['kind'] == kind]
        if len(found) != 1:
            raise ValueError(f'Expected exactly one original {dataset}/{kind} receipt')
        job = found[0]
        if not str(job['job_id']).isdigit():
            raise ValueError('Non-numeric job ID in original receipt')
        args = job['command']
        if not isinstance(args, list) or not all(isinstance(x, str) for x in args) or Path(args[0]).name != 'sbatch' or '--wrap' in args:
            raise ValueError('Original receipt is not a recognized structured sbatch command')
        script = 'prepare.sbatch' if kind == 'download_vet' else 'report.sbatch' if kind == 'report' else 'worker.sbatch'
        offset = 3 if kind == 'report' else 4
        if Path(args[-offset]).resolve() != repo/'slurm'/script or Path(args[-offset+1]).resolve() != repo:
            raise ValueError('Original job script/repository does not match this working directory')
        if not (repo/'slurm'/script).is_file():
            raise ValueError(f'Missing original script {script}')
        selected.append(job)
    if selected[0]['job_id'] != '3581003':
        raise ValueError('This recovery targets timed-out audit 3581003; the receipt identifies a different run')
    return selected


def parent_state(job_id):
    output = command(['sacct', '-X', '-n', '-P', '-j', job_id,
                      '--format=JobID,State,ExitCode,Elapsed,Timelimit']).stdout
    rows = [line.split('|') for line in output.splitlines() if line.split('|')[0].strip() == job_id]
    if not rows:
        raise RuntimeError('No accounting record for the original audit; no recovery jobs submitted')
    fields = [x.strip() for x in rows[-1]]
    return dict(zip(['job_id', 'state', 'exit_code', 'elapsed', 'time_limit'], fields[:5]))


def pending_states(job_id):
    p = command(['squeue', '-h', '-j', job_id, '-o', '%T'], check=False)
    if p.returncode:
        if 'invalid job id' in p.stderr.lower():
            return []
        raise RuntimeError(p.stderr.strip() or 'Unable to inspect original downstream jobs')
    return [line.strip() for line in p.stdout.splitlines() if line.strip()]


def ensure_obsolete_pending(jobs):
    for job in jobs:
        states = pending_states(job['job_id'])
        if any(state != 'PENDING' for state in states):
            raise RuntimeError(f"Original downstream job {job['job_id']} is active ({states}); stopped to avoid duplicate work")


def sam40_status(repo):
    matrix = repo/'runs'/'sam40_full.jsonl'
    if not matrix.is_file():
        return {'expected': None, 'completed': 0, 'note': 'No original SAM40 matrix found; no SAM40 work is submitted or changed'}
    rows = [json.loads(line) for line in matrix.read_text().splitlines() if line.strip()]
    complete, invalid = [], []
    for index, row in enumerate(rows):
        folder = (repo/row['out']).resolve()
        if not folder.is_relative_to(repo/'runs'):
            raise ValueError('Unexpected result path outside repository runs/')
        p = folder/'result.json'
        if not p.is_file():
            continue
        try:
            r = json.loads(p.read_text())
            if r['status'] != 'completed' or r['dataset'] != 'sam40' or r['origin'] != 'real' or r['config'] != row['config']:
                raise ValueError('Result metadata does not match planned real-data experiment')
            complete.append(index)
        except (KeyError, ValueError, json.JSONDecodeError):
            invalid.append(index)
    return {'expected': len(rows), 'completed': len(complete), 'invalid_indices': invalid,
            'missing_indices': sorted(set(range(len(rows)))-set(complete)-set(invalid))}


def support_bundle(repo, state, sam):
    folder = repo/'diagnostics'
    folder.mkdir(exist_ok=True)
    inventory = [{'file': str(p.relative_to(repo)), 'bytes': p.stat().st_size}
                 for p in sorted((repo/'data'/'hci'/'raw').rglob('*')) if p.is_file()]
    atomic_json(folder/'current_status.json', {'original_hci_audit': state, 'sam40': sam, 'hci_cache_inventory': inventory})
    target = folder/'EEG_Athena_Status.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        fixed = [folder/'current_status.json', repo/'runs'/'submission.json', repo/'runs'/'hci_pilot.jsonl',
                 repo/'runs'/'hci_full.jsonl', repo/'runs'/'sam40_full.jsonl',
                 repo/'data'/'processed'/'hci.audit.json', repo/'data'/'processed'/'hci.vetting.json',
                 repo/'data'/'processed'/'sam40.vetting.json']
        candidates = fixed+list((repo/'logs').glob('eeg-hci-audit_3581003_*.log'))+list((repo/'runs'/'sam40'/'full').rglob('result.json'))
        for p in candidates:
            if p.is_file():
                z.write(p, str(p.relative_to(repo)))
    return target


def recover(repo, jobs, hours, state, sam):
    if state['state'].split()[0].rstrip('+') != 'TIMEOUT':
        raise RuntimeError(f"Audit state is {state['state']}, not TIMEOUT; inspect its log before choosing a repair")
    if not 4 <= hours <= 24:
        raise ValueError('Recovery allocation must be 4--24 hours')
    receipt_path = repo/'runs'/'hci_recovery_submission.json'
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        raise RuntimeError(f"Recovery receipt already exists: {receipt_path}\nState: {previous.get('state')}; accepted jobs: {previous.get('jobs')}. No duplicate jobs submitted")
    ensure_obsolete_pending(jobs[1:])
    partition = value(jobs[0]['command'], '--partition')
    partition_info = command(['scontrol', '-o', 'show', 'partition', partition]).stdout
    match = re.search(r'\bMaxTime=(\S+)', partition_info)
    if not match:
        raise RuntimeError('Cannot verify the CPU partition time limit; no jobs submitted')
    if hours*3600 > duration_seconds(match.group(1)):
        raise RuntimeError(f"Partition {partition} allows MaxTime={match.group(1)}; requested {hours} hours. No jobs submitted. A cached retry with --hours 4 may fit the allowed allocation")
    for job in jobs:
        if job['kind'] in {'pilot_array', 'full_array'}:
            matrix = Path(job['command'][-1])
            if not matrix.is_file():
                raise RuntimeError(f'Missing original experiment matrix: {matrix}')
    # An exclusive lock prevents two copies from issuing the same recovery submissions.
    lock = repo/'runs'/'hci_recovery.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    ledger = {'state': 'submitting', 'original_audit': state, 'cpu_hours': hours, 'sam40': sam,
              'created_utc': datetime.now(timezone.utc).isoformat(), 'jobs': [], 'obsolete_pending_jobs_cancelled': []}
    atomic_json(receipt_path, ledger)
    try:
        dependency = None
        for original in jobs:
            args = option(original['command'], '--dependency', 'afterok:'+dependency if dependency else None)
            args = option(args, '--job-name', value(args, '--job-name')+'-retry')
            if original['kind'] == 'download_vet':
                args = option(args, '--time', f'{hours:02d}:00:00')
            # A finished, older SAM40 job may be past MinJobAge. Its results are retained;
            # the fresh report depends on the NEW HCI full array, not the expired old chain.
            ledger['in_flight_command'] = args
            atomic_json(receipt_path, ledger)
            reply = command(args).stdout.strip()
            new_id = reply.split(';')[0]
            if not new_id.isdigit():
                raise RuntimeError(f'Unexpected sbatch reply {reply!r}; inspect the saved in-flight command before retrying')
            ledger['jobs'].append({'kind': original['kind'], 'dataset': original['dataset'], 'job_id': new_id, 'command': args})
            ledger.pop('in_flight_command', None)
            atomic_json(receipt_path, ledger)
            dependency = new_id
            print(f"Accepted {original['kind']}: {new_id}", flush=True)
        # Cancel ONLY obsolete pending jobs, after all replacements have been accepted.
        for original in jobs[1:]:
            states = pending_states(original['job_id'])
            if states and all(x == 'PENDING' for x in states):
                command(['scancel', original['job_id']])
                ledger['obsolete_pending_jobs_cancelled'].append(original['job_id'])
                atomic_json(receipt_path, ledger)
        ledger['state'] = 'submitted'
        atomic_json(receipt_path, ledger)
    except BaseException:
        ledger['state'] = 'partial_submission_inspect_receipt'
        atomic_json(receipt_path, ledger)
        raise
    finally:
        lock.unlink(missing_ok=True)
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', default='.')
    parser.add_argument('--resume', action='store_true', help='Submit only the replacement HCI chain after confirming TIMEOUT')
    parser.add_argument('--hours', type=int, default=8)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(RecoveryTests)
        outcome = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if outcome.wasSuccessful() else 1)
    repo = Path(args.repo).resolve()
    manifest = repo/'runs'/'submission.json'
    if not manifest.is_file():
        raise RuntimeError('Run this from /lustre/home/bargaouin/eeg-response-bench; original runs/submission.json is required')
    jobs = required_jobs(json.loads(manifest.read_text()), repo)
    state = parent_state(jobs[0]['job_id'])
    sam = sam40_status(repo)
    bundle = support_bundle(repo, state, sam)
    print('Original HCI audit:', json.dumps(state))
    print('SAM40 real full-study results:', json.dumps(sam))
    print('Status/results bundle (no raw EEG or model weights):', bundle)
    if args.resume:
        ledger = recover(repo, jobs, args.hours, state, sam)
        print('Recovery receipt:', repo/'runs'/'hci_recovery_submission.json')
        print('HCI downloads will reuse verified files and resume partial files. SAM40 was not rerun.')
        if sam['expected'] is not None and sam['completed'] != sam['expected']:
            print('SAM40 result coverage is incomplete; the final aggregate must be reviewed as partial.')
        print('Monitor: squeue -u bargaouin')
    else:
        print('Inspection only. To resume this confirmed timeout: python resume_eeg_hci.py --resume')


class RecoveryTests(unittest.TestCase):
    def test_option_preserves_literal_script_arguments(self):
        original = ['sbatch', '--time', '04:00:00', '/repo/prepare.sbatch', '/repo', '/repo/env/bin/python', 'hci']
        changed = option(original, '--time', '08:00:00')
        self.assertEqual(changed[-4:], original[-4:])
        self.assertEqual(value(changed, '--time'), '08:00:00')
        self.assertEqual(value(original, '--time'), '04:00:00')

    def test_new_dependency_replaces_failed_parent(self):
        args = ['sbatch', '--dependency', 'afterok:3581003', 'script']
        self.assertEqual(value(option(args, '--dependency', 'afterok:999'), '--dependency'), 'afterok:999')

    def test_time_parsing(self):
        self.assertEqual(duration_seconds('1-02:30:00'), 95400)
        self.assertEqual(duration_seconds('04:00:00'), 14400)
        self.assertEqual(duration_seconds('60'), 3600)
        self.assertTrue(math.isinf(duration_seconds('UNLIMITED')))

    def test_running_parent_is_not_restarted(self):
        with self.assertRaisesRegex(RuntimeError, 'not TIMEOUT'):
            recover(Path('/unused'), [], 8, {'state': 'RUNNING'}, {})

    def test_timeout_is_not_success_even_with_zero_exit_code(self):
        fake = subprocess.CompletedProcess([], 0, '3581003|TIMEOUT|0:0|04:00:21|04:00:00|\n', '')
        with mock.patch(__name__+'.command', return_value=fake):
            self.assertEqual(parent_state('3581003')['state'], 'TIMEOUT')

    def test_active_old_children_block_duplicate_training(self):
        with mock.patch(__name__+'.pending_states', return_value=['RUNNING']):
            with self.assertRaisesRegex(RuntimeError, 'avoid duplicate'):
                ensure_obsolete_pending([{'job_id': '3581004'}])

    def test_sam40_result_metadata_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo/'runs').mkdir()
            row = {'out': 'runs/sam40/full/method', 'config': {'seed': 11}}
            (repo/'runs'/'sam40_full.jsonl').write_text(json.dumps(row)+'\n')
            folder = repo/row['out']; folder.mkdir(parents=True)
            (folder/'result.json').write_text(json.dumps({'status': 'completed', 'dataset': 'sam40', 'origin': 'real', 'config': {'seed': 11}}))
            self.assertEqual(sam40_status(repo)['completed'], 1)
            (folder/'result.json').write_text('{}')
            self.assertEqual(sam40_status(repo)['invalid_indices'], [0])

    def test_existing_recovery_receipt_prevents_duplicate_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp); (repo/'runs').mkdir()
            atomic_json(repo/'runs'/'hci_recovery_submission.json', {'state': 'submitted', 'jobs': [{'job_id': '999'}]})
            with self.assertRaisesRegex(RuntimeError, 'No duplicate jobs'):
                recover(repo, [], 8, {'state': 'TIMEOUT'}, {})

    def test_recovery_relinks_hci_and_cancels_only_obsolete_jobs_after_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp); (repo/'runs').mkdir()
            (repo/'runs'/'hci_pilot.jsonl').write_text('{}\n')
            (repo/'runs'/'hci_full.jsonl').write_text('{}\n')
            jobs = self.fake_jobs(repo)
            calls = []
            def fake(args, check=True):
                calls.append(list(args))
                if args[0] == 'squeue':
                    return subprocess.CompletedProcess(args, 0, 'PENDING\n', '')
                if args[0] == 'scontrol':
                    return subprocess.CompletedProcess(args, 0, 'PartitionName=cpu MaxTime=1-00:00:00', '')
                if args[0] == 'sbatch':
                    count = sum(x[0] == 'sbatch' for x in calls)
                    return subprocess.CompletedProcess(args, 0, str(999+count)+'\n', '')
                if args[0] == 'scancel':
                    self.assertEqual(sum(x[0] == 'sbatch' for x in calls), 4)
                    return subprocess.CompletedProcess(args, 0, '', '')
                raise AssertionError(args)
            with mock.patch(__name__+'.command', side_effect=fake):
                result = recover(repo, jobs, 8, {'state': 'TIMEOUT'}, {'completed': 255, 'expected': 255})
            submitted = [x for x in calls if x[0] == 'sbatch']
            self.assertEqual(value(submitted[0], '--time'), '08:00:00')
            self.assertEqual([value(x, '--dependency') for x in submitted], [None, 'afterok:1000', 'afterok:1001', 'afterok:1002'])
            self.assertEqual([x[1] for x in calls if x[0] == 'scancel'], ['3581004', '3581005', '3581006'])
            self.assertEqual(result['state'], 'submitted')
            self.assertEqual(len(result['jobs']), 4)
            self.assertEqual(value(jobs[0]['command'], '--time'), '04:00:00')

    def test_partial_acceptance_is_preserved_and_no_old_jobs_cancelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp); (repo/'runs').mkdir()
            (repo/'runs'/'hci_pilot.jsonl').write_text('{}\n')
            (repo/'runs'/'hci_full.jsonl').write_text('{}\n')
            jobs, calls = self.fake_jobs(repo), []
            def fake(args, check=True):
                calls.append(list(args))
                if args[0] == 'squeue':
                    return subprocess.CompletedProcess(args, 0, 'PENDING\n', '')
                if args[0] == 'scontrol':
                    return subprocess.CompletedProcess(args, 0, 'MaxTime=UNLIMITED', '')
                if args[0] == 'sbatch':
                    if sum(x[0] == 'sbatch' for x in calls) == 1:
                        return subprocess.CompletedProcess(args, 0, '1000\n', '')
                    raise RuntimeError('Simulated scheduler rejection')
                raise AssertionError(args)
            with mock.patch(__name__+'.command', side_effect=fake):
                with self.assertRaisesRegex(RuntimeError, 'scheduler rejection'):
                    recover(repo, jobs, 8, {'state': 'TIMEOUT'}, {})
            saved = json.loads((repo/'runs'/'hci_recovery_submission.json').read_text())
            self.assertEqual(saved['state'], 'partial_submission_inspect_receipt')
            self.assertEqual(saved['jobs'][0]['job_id'], '1000')
            self.assertFalse(any(x[0] == 'scancel' for x in calls))

    @staticmethod
    def fake_jobs(repo):
        result = []
        for job_id, kind, dataset, name, script, extra in [
            ('3581003', 'download_vet', 'hci', 'eeg-hci-audit', 'prepare.sbatch', 'hci'),
            ('3581004', 'pilot_array', 'hci', 'eeg-hci-pilot', 'worker.sbatch', str(repo/'runs'/'hci_pilot.jsonl')),
            ('3581005', 'full_array', 'hci', 'eeg-hci-full', 'worker.sbatch', str(repo/'runs'/'hci_full.jsonl')),
            ('3581006', 'report', 'all', 'eeg-report', 'report.sbatch', None),
        ]:
            args = ['sbatch', '--parsable', '--job-name', name, '--partition', 'cpu' if kind in {'report', 'download_vet'} else 'gpu-a100', '--time', '04:00:00']
            if kind != 'download_vet':
                args += ['--dependency', 'afterok:EXPIRED']
            args += [str(repo/'slurm'/script), str(repo), sys.executable]
            if extra is not None:
                args.append(extra)
            result.append({'job_id': job_id, 'dataset': dataset, 'kind': kind, 'command': args})
        return result


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, FileExistsError, KeyError, OSError) as error:
        print('STOPPED:', error, file=sys.stderr)
        raise SystemExit(2)
