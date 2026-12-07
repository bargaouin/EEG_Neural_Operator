"""Official-source preparation for an external cohort and an EOG benchmark."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import urllib.request

import numpy as np
from scipy import signal
from eeg_operator.data import CHANNELS, sha256, write_json

PHYSIO = "https://physionet.org/files/eegmmidb/1.0.0/"
GITHUB = "https://api.github.com/repos/ncclabsustech/EEGdenoiseNet/contents/"


def fetch(url, target, expected=None, git_sha=None):
    target = Path(target); target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or (expected is not None and sha256(target) != expected):
        request = urllib.request.Request(url, headers={"User-Agent": "EEG-Operator-Research/0.2"})
        with urllib.request.urlopen(request, timeout=90) as response, target.with_suffix(target.suffix+".part").open("wb") as stream:
            while True:
                block = response.read(2**20)
                if not block: break
                stream.write(block)
        target.with_suffix(target.suffix+".part").replace(target)
    data = target.read_bytes()
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Publisher checksum mismatch: {target}")
    if git_sha is not None and hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() != git_sha:
        raise ValueError(f"Official Git blob mismatch: {target}")
    return {"path": str(target), "url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "git_blob_sha": git_sha}


def physionet(cache, output):
    import pyedflib
    cache, output = Path(cache), Path(output)
    cache.mkdir(parents=True, exist_ok=True)
    fetch(PHYSIO+"SHA256SUMS.txt", cache/"SHA256SUMS.txt")
    checks = {}
    for line in (cache/"SHA256SUMS.txt").read_text().splitlines():
        h, name = line.split(maxsplit=1); checks[name.strip().lstrip("*")] = h
    names = [f"S{p:03d}/S{p:03d}R{run:02d}.edf" for p in range(1,25) for run in (1,2)]
    def download(name):
        return fetch(PHYSIO+name, cache/name, expected=checks[name])
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(download, names))
    write_json(cache/"download_receipts.json", receipts)
    rng = np.random.default_rng(1729)
    windows, persons, phases, hashes, audit = [], [], [], [], []
    for person in range(1,25):
        signals = []
        try:
            for run in (1,2):
                path = cache/f"S{person:03d}/S{person:03d}R{run:02d}.edf"
                with pyedflib.EdfReader(str(path)) as raw:
                    mapping = {re.sub(r"[^A-Z0-9]", "", ch.upper()): i for i,ch in enumerate(raw.getSignalLabels())}
                    chosen = [mapping[ch] for ch in CHANNELS]
                    if any(raw.getSampleFrequency(i) != 160 for i in chosen): raise ValueError("Unexpected native sample rate")
                    if len({raw.getPhysicalDimension(i) for i in chosen}) != 1: raise ValueError("Mixed EEG amplitude units")
                    x = np.stack([raw.readSignal(i) for i in chosen])
                if not np.isfinite(x).all(): raise ValueError("Nonfinite recording")
                sos = signal.butter(4,[1,40],fs=160,btype="bandpass",output="sos")
                x = signal.resample_poly(signal.sosfiltfilt(sos,x,axis=-1),4,5,axis=-1).astype(np.float32)
                signals.append(x)
            scale = np.sqrt(np.mean(signals[0].astype(float)**2))
            if not np.isfinite(scale) or scale < 1e-10: raise ValueError("Unusable R01 calibration RMS")
            temporary = []
            for phase,x in enumerate(signals):
                n=x.shape[-1]//256
                candidates=[]
                for index in range(n):
                    value=x[:,index*256:(index+1)*256]/scale
                    if np.std(value,axis=-1).min()<1e-5 or np.ptp(value,axis=-1).max()>30: continue
                    candidates.append(np.clip(value,-8,8).astype(np.float32))
                if len(candidates)<18: raise ValueError("Fewer than 18 admissible windows in a run")
                for i in rng.choice(len(candidates),18,replace=False): temporary.append((candidates[i],phase))
            for value,phase in temporary:
                windows.append(value);persons.append(f"physionet:S{person:03d}");phases.append(phase)
                hashes.append(hashlib.sha256(value.tobytes()).hexdigest())
            audit.append({"subject":person,"status":"admitted","windows":36})
        except (ValueError,KeyError) as exc:
            audit.append({"subject":person,"status":"quarantined","reason":str(exc)})
    if len(set(persons))<16:raise ValueError("Fewer than 16 external participants admitted")
    if len(set(hashes))!=len(hashes):raise ValueError("Duplicate external EEG windows")
    metadata={"origin":"real","dataset":"physionet_mmi","sampling_hz":128,"channels":CHANNELS,
              "units":"participant-baseline-relative amplitude","source":PHYSIO,"native_sampling_hz":160,
              "evaluation":"external source-trained transfer; observed R01 RMS calibration; no target fitting",
              "phases":["eyes_open","eyes_closed"],"clinical_claim":None,"reference_is_artifact_free":False,
              "splits":{"test":sorted(set(persons))},"audit":audit,"independent_unit":"participant"}
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,reference=np.stack(windows),participant=np.asarray(persons),phase=np.asarray(phases),window_sha256=np.asarray(hashes),metadata=json.dumps(metadata))
    write_json(output.with_suffix('.manifest.json'),{**metadata,"shape":list(np.asarray(windows).shape),"sha256":sha256(output)})
    print('Prepared external cohort:',len(set(persons)),'participants',len(windows),'windows',flush=True)
    return output


def eegdenoisenet(cache,output):
    cache,output=Path(cache),Path(output);cache.mkdir(parents=True,exist_ok=True)
    entries=json.load(urllib.request.urlopen(GITHUB+"data",timeout=40))
    entries={e['name']:e for e in entries}
    receipts=[]
    for name in ['EEG_all_epochs.npy','EOG_all_epochs.npy']:
        e=entries[name];receipts.append(fetch(e['download_url'],cache/name,git_sha=e['sha']))
    # The official paper identifies both these 512-sample arrays as 2 s at 256 Hz.
    # EMG release formats differ; no EMG sample rate is guessed here.
    eeg=np.load(cache/'EEG_all_epochs.npy',allow_pickle=False)
    eog=np.load(cache/'EOG_all_epochs.npy',allow_pickle=False)
    if eeg.ndim!=2 or eog.ndim!=2 or eeg.shape[1]!=512 or eog.shape[1]!=512:raise ValueError("Official 256-Hz EEG/EOG schema changed")
    if not np.isfinite(eeg).all() or not np.isfinite(eog).all():raise ValueError("Nonfinite source epochs")
    sos=signal.butter(4,[1,40],fs=256,btype='bandpass',output='sos')
    eeg=signal.resample_poly(signal.sosfiltfilt(sos,eeg,axis=-1),1,2,axis=-1).astype(np.float32)
    eog=signal.resample_poly(eog,1,2,axis=-1).astype(np.float32)
    def unique(a):
        seen={}
        for i,v in enumerate(a):seen.setdefault(hashlib.sha256(v.tobytes()).hexdigest(),i)
        ix=np.array(sorted(seen.values()));return a[ix],ix
    source_clean_count=len(eeg)
    eeg,clean_original=unique(eeg);eog,artifact_original=unique(eog)
    rng=np.random.default_rng(1729);chosen=rng.permutation(len(eeg))[:640]
    eeg=eeg[chosen];clean_original=clean_original[chosen]
    ids=np.asarray([f'clean_epoch:{i:05d}' for i in clean_original])
    splits={'train':ids[:384].tolist(),'validation':ids[384:512].tolist(),'test':ids[512:640].tolist()}
    perm=rng.permutation(len(eog));n=len(perm);artifact_splits={'train':perm[:int(n*.6)],'validation':perm[int(n*.6):int(n*.8)],'test':perm[int(n*.8):]}
    meta={'origin':'real','dataset':'eegdenoisenet_eog','sampling_hz':128,'native_sampling_hz':256,
          'channels':['single_channel'],'units':'publisher standardized amplitude after filtering/resampling',
          'source':'https://github.com/ncclabsustech/EEGdenoiseNet','splits':splits,
          'independent_unit':'clean reference epoch; donor identities unavailable',
          'subject_disjoint_claim':False,'artifact_pool_disjoint':True,'clinical_claim':None,
          'reference_is_artifact_free':'publisher-designated clean EEG; no independent physiological certification',
          'source_clean_epochs':source_clean_count,'sampled_clean_epochs':640,
          'emg_exclusion':'Not used; sampling-rate/release-format ambiguity is not guessed',
          'snr_train_db':[-7,2],'snr_test_db':[-7,-3,2],
          'benchmark':'small adapted single-channel EOG benchmark, not exact official-paper protocol replication'}
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,reference=eeg[:,None,:],participant=ids,phase=np.zeros(len(eeg),dtype=int),metadata=json.dumps(meta))
    np.savez_compressed(output.with_name('eegdenoisenet_eog_artifacts.npz'),eog=eog,original_epoch=artifact_original,**artifact_splits)
    write_json(output.with_suffix('.manifest.json'),{**meta,'sha256':sha256(output),'artifact_counts':{k:len(v) for k,v in artifact_splits.items()},'download_receipts':receipts})
    write_json(cache/'download_receipts.json',receipts)
    print('Prepared EEGdenoiseNet:',640,'unique clean epochs; disjoint EEG and EOG split pools',flush=True)
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['physionet','eegdenoisenet','all'],default='all');p.add_argument('--cache',type=Path,default=Path('source_cache'));a=p.parse_args()
    if a.dataset in ['physionet','all']:physionet(a.cache/'physionet',Path('data/physionet_mmi_external.npz'))
    if a.dataset in ['eegdenoisenet','all']:eegdenoisenet(a.cache/'eegdenoisenet',Path('data/eegdenoisenet_eog_subset.npz'))


if __name__=='__main__':main()
