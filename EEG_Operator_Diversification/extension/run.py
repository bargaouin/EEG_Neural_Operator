"""Fair SAM40 comparator, frozen external transfer, and single-channel EOG study."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from eeg_operator import run as original
from eeg_operator.baselines import BASELINES,fit_wiener,predict_baseline,robust
from eeg_operator.corruption import evaluation_grid,corrupt as source_corrupt
from eeg_operator.data import load_subset,sha256,write_json
from eeg_operator.models import METHODS,hampel,make_model as original_factory,parameter_count,predict


class FairCNN(nn.Module):
    """Same robust frontend, residual and loss; width matches FNO within 1%."""
    def __init__(self,scale,config):
        super().__init__();channels=len(scale)
        w=config['width'];layers=config['layers'];modes=config['modes']
        target=layers*(2*w*w*modes+w*w+w)+w*w+2*w+2*w*channels+channels
        width=min(range(1,161),key=lambda w:abs(14*w*w+(14*channels+3)*w+channels-target))
        self.width=width
        self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32)[None,:,None])
        self.net=nn.Sequential(nn.Conv1d(channels,width,7,padding=3),nn.GELU(),nn.Conv1d(width,width,7,padding=3),nn.GELU(),nn.Conv1d(width,width,7,padding=3),nn.GELU(),nn.Conv1d(width,channels,7,padding=3))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        if abs(parameter_count(self)-target)/target>.01:raise ValueError('CNN parameter match exceeds 1%')
    def forward(self,y):
        z=hampel(y/self.scale)
        return (z+self.net(z))*self.scale


def factory(method,scale,config):
    return FairCNN(scale,config) if method=='cnn_fair' else original_factory(method,scale,config)


def eog_corrupt(reference,rng,pool,snr=None):
    indices=rng.integers(len(pool),size=(len(reference),reference.shape[1]))
    noise=pool[indices].astype(np.float32)
    levels=rng.uniform(-7,2,len(reference)) if snr is None else np.broadcast_to(snr,(len(reference),))
    signal=np.mean(reference.astype(float)**2,axis=(1,2),keepdims=True)
    power=np.mean(noise.astype(float)**2,axis=(1,2),keepdims=True)
    gain=np.sqrt(signal/power.clip(1e-12)*10**(-levels[:,None,None]/10))
    return (reference+gain*noise).astype(np.float32)


def eog_grid(reference,ids,phase,pool,seed):
    rng=np.random.default_rng(seed);out={k:[] for k in ['noisy','reference','participant','phase','kind','snr_db','reference_index']}
    for level in [-7.,-3.,2.]:
        out['noisy'].append(eog_corrupt(reference,rng,pool,level));out['reference'].append(reference)
        out['participant'].extend(ids);out['phase'].extend(phase);out['kind'].extend(['recorded_eog']*len(reference));out['snr_db'].extend([level]*len(reference));out['reference_index'].extend(range(len(reference)))
    return {k:np.concatenate(v) if k in ['noisy','reference'] else np.asarray(v) for k,v in out.items()}


def save_rows(path,rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,list(rows[0]));writer.writeheader();writer.writerows(rows)


def fit(method,seed,x,val,scale,config,folder,device,fingerprint):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'fit_identity.json';identity={'data_sha256':fingerprint,'config':config,'method':method,'seed':seed,'extension_run_sha256':sha256(__file__)}
    if marker.exists() and json.loads(marker.read_text())!=identity:raise ValueError('Completed-fit data/config mismatch')
    if (folder/'training.json').exists() and (folder/'model.pt').exists() and marker.exists():
        print('Reusing fit',method,seed,flush=True)
    else:
        original.fit_model(method,seed,x,val,scale,config,folder,device)
        write_json(marker,identity)
    return folder/'model.pt'


def load_model(method,path,config,device):
    state=torch.load(path,map_location='cpu',weights_only=True)
    scale=state['scale'].numpy().reshape(-1)
    model=factory(method,scale,config).to(device);model.load_state_dict(state)
    return model


def evaluate(folder,grid,model_paths,config,device,baseline_parameters,metadata,reference):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);rows=[];clean=[];examples={}
    np.savez_compressed(folder/'baseline_parameters.npz',**baseline_parameters)
    example_index=int(np.flatnonzero(grid['reference_index']==0)[0])
    examples['reference']=grid['reference'][example_index];examples['noisy']=grid['noisy'][example_index]
    def add(method,seed,values,dt,nparams,clean_values):
        rows.extend(original.evaluate(method,seed,values,grid,dt,nparams))
        for person in np.unique(reference['participant']):
            keep=reference['participant']==person
            a=reference['reference'][keep];b=clean_values[keep]
            error=np.mean((a.astype(float)-b)**2,axis=(1,2))/np.mean(a.astype(float)**2,axis=(1,2)).clip(1e-12)
            clean.append({'method':method,'seed':seed,'unit':str(person),'clean_input_nmse':float(error.mean())})
        if seed in (-1,config['seeds'][0]):examples[method]=values[example_index]
    for method in BASELINES:
        t=time.time();prediction=predict_baseline(method,grid['noisy'],baseline_parameters);dt=time.time()-t
        untouched=predict_baseline(method,reference['reference'],baseline_parameters)
        add(method,-1,prediction,dt,int(baseline_parameters[method].size) if method in baseline_parameters else 0,untouched)
    for (method,seed),path in model_paths.items():
        model=load_model(method,path,config,device)
        if device=='cuda':torch.cuda.synchronize()
        t=time.time();prediction=predict(model,grid['noisy'],device)
        if device=='cuda':torch.cuda.synchronize()
        dt=time.time()-t;untouched=predict(model,reference['reference'],device)
        add(method,seed,prediction,dt,parameter_count(model),untouched)
        print('Evaluated',metadata['dataset'],method,seed,flush=True)
    save_rows(folder/'participant_metrics.csv',rows);save_rows(folder/'clean_input_metrics.csv',clean)
    np.savez_compressed(folder/'fixed_example.npz',**examples)
    write_json(folder/'evaluation_manifest.json',{**metadata,'config':config,'environment':original.environment(device),'evaluation_views':len(grid['noisy']),'units_evaluated':len(np.unique(grid['participant'])),'status':'completed','baseline_fitting':metadata.get('baseline_fitting'),'fixed_example_condition':{'kind':str(grid['kind'][example_index]),'snr_db':float(grid['snr_db'][example_index]),'reference_index':int(grid['reference_index'][example_index])}})


def run(root,out,config,device,development=False,selected=None):
    started=time.time();root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(min(4,int(os.getenv('SLURM_CPUS_PER_TASK','4'))))
    original.make_model=factory
    original.corrupt=source_corrupt
    source=root/'source_sam40';source_manifest=json.loads((source/'run_manifest.json').read_text())
    for name,digest in source_manifest['environment']['source_hashes'].items():
        if sha256(root/'eeg_operator'/name)!=digest:raise ValueError('Original behavioral source changed: '+name)
    if sha256(root/'data/sam40_denoising_subset.npz')!=source_manifest['data_sha256']:raise ValueError('Original SAM40 subset changed')
    x,ids,phase,meta,split=load_subset(root/'data/sam40_denoising_subset.npz')
    scale=np.sqrt(np.mean(x[split['train']].astype(float)**2,axis=(0,2))).astype(np.float32).clip(.05)
    val=evaluation_grid(x[split['validation']],ids[split['validation']],phase[split['validation']],config['evaluation_seed']+1)
    fair={}
    for seed in config['seeds']:
        fair[('cnn_fair',seed)]=fit('cnn_fair',seed,x[split['train']],val,scale,config,out/'sam40_fair_fit'/str(seed),device,sha256(root/'data/sam40_denoising_subset.npz'))
    model_paths={}
    for method in (METHODS if selected is None else selected):
        for seed in config['seeds']:model_paths[(method,seed)]=source/'models'/method/str(seed)/'model.pt'
    model_paths.update(fair)
    with np.load(source/'baseline_parameters.npz',allow_pickle=False) as z:frozen_baselines={k:z[k] for k in z.files}
    if not development:
        target='test';sam_grid=evaluation_grid(x[split[target]],ids[split[target]],phase[split[target]],config['evaluation_seed'])
        evaluate(out/'sam40_fairness',sam_grid,model_paths,config,device,frozen_baselines,{'dataset':'sam40','unit_type':'participant','evaluation':'original held-out people; new fair CNN fitted on original training/validation only','baseline_fitting':'frozen original SAM40 training','data_sha256':sha256(root/'data/sam40_denoising_subset.npz')},{'reference':x[split[target]],'participant':ids[split[target]]})
        ex,ei,ep,em,es=load_subset(root/'data/physionet_mmi_external.npz')
        external_grid=evaluation_grid(ex,ei,ep,config['evaluation_seed'])
        evaluate(out/'physionet_transfer',external_grid,model_paths,config,device,frozen_baselines,{'dataset':'physionet_mmi','unit_type':'participant','evaluation':'source-trained transfer with observed baseline RMS calibration; no target fitting','baseline_fitting':'frozen SAM40 training','data_sha256':sha256(root/'data/physionet_mmi_external.npz'),'data_metadata':em},{'reference':ex,'participant':ei})
    # A separate single-channel model is trained for EEGdenoiseNet; 8-channel weights are never tiled or reused.
    data=root/'data/eegdenoisenet_eog_subset.npz';ex,ei,ep,em,es=load_subset(data)
    with np.load(root/'data/eegdenoisenet_eog_artifacts.npz',allow_pickle=False) as z:
        pools={k:z['eog'][z[k]] for k in ['train','validation','test']}
    original.corrupt=lambda reference,rng:eog_corrupt(reference,rng,pools['train'])
    escale=np.sqrt(np.mean(ex[es['train']].astype(float)**2,axis=(0,2))).astype(np.float32).clip(.05)
    ev=eog_grid(ex[es['validation']],ei[es['validation']],ep[es['validation']],pools['validation'],config['evaluation_seed']+1)
    epths={}
    fingerprint=hashlib.sha256((sha256(data)+sha256(root/'data/eegdenoisenet_eog_artifacts.npz')).encode()).hexdigest()
    for method in list(METHODS if selected is None else selected)+['cnn_fair']:
        for seed in config['seeds']:epths[(method,seed)]=fit(method,seed,ex[es['train']],ev,escale,config,out/'eegdenoisenet_fit'/method/str(seed),device,fingerprint)
    target='validation' if development else 'test';grid=eog_grid(ex[es[target]],ei[es[target]],ep[es[target]],pools[target],config['evaluation_seed']+(1 if development else 0))
    fit_grid=eog_grid(ex[es['train']],ei[es['train']],ep[es['train']],pools['train'],config['evaluation_seed']+2)
    fitted={'wiener':fit_wiener(fit_grid['noisy'],fit_grid['reference']),'hampel_wiener':fit_wiener(robust(fit_grid['noisy']),fit_grid['reference'])}
    evaluate(out/'eegdenoisenet_eog',grid,epths,config,device,fitted,{'dataset':'eegdenoisenet_eog','unit_type':'clean_reference_epoch','evaluation_split':target,'subject_disjoint_claim':False,'evaluation':'adapted EEG/EOG epoch-disjoint benchmark; donor identity unavailable','baseline_fitting':'training EEG and training EOG pools only','data_sha256':sha256(data),'data_metadata':em},{'reference':ex[es[target]],'participant':ei[es[target]]})
    write_json(out/'completion.json',{'status':'completed','development':development,'seconds':time.time()-started,'config':config,'source_job_id':source_manifest['environment']['slurm_job_id'],'source_data_sha256':source_manifest['data_sha256'],'environment':original.environment(device),'new_cohort_test_evaluated':not development,'extension_source_hashes':{f.name:sha256(f) for f in Path(__file__).parent.glob('*.py')}})


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results/diversification'));p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--development',action='store_true');p.add_argument('--steps',type=int);p.add_argument('--seeds',type=int,nargs='+');p.add_argument('--methods',nargs='+',choices=METHODS);a=p.parse_args()
    config=json.loads(Path('configs/today.json').read_text())
    if not a.development and ((a.steps is not None and a.steps!=800) or (a.seeds is not None and a.seeds!=[11,29,47])):raise ValueError('The full fixed-budget comparison uses 800 steps and seeds 11,29,47; use --development for short validation checks')
    if a.steps is not None:config['steps']=a.steps
    if a.seeds is not None:config['seeds']=a.seeds
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('No CUDA allocation')
    run(Path.cwd(),a.out,config,device,a.development,a.methods)


if __name__=='__main__':main()
