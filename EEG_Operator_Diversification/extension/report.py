"""Dataset-specific tables and figures; no pooling of cohorts or unit types."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv,json
from pathlib import Path
import numpy as np
from eeg_operator.data import write_json
from eeg_operator.report import LABELS

LABELS={**LABELS,'cnn_fair':'Matched robust CNN'}


def summarize(folder):
    manifest=json.loads((folder/'evaluation_manifest.json').read_text())
    rows=list(csv.DictReader((folder/'participant_metrics.csv').open()))
    measures=['nmse','snr_improvement_db','correlation','log_band_error']
    methods=list(dict.fromkeys(r['method'] for r in rows));units=sorted({r['participant'] for r in rows})
    arrays={};aggregate=[];draw=np.random.default_rng(20261130).integers(len(units),size=(10000,len(units)))
    people=manifest['unit_type']=='participant'
    clean=list(csv.DictReader((folder/'clean_input_metrics.csv').open()))
    for method in methods:
        selection=[r for r in rows if r['method']==method];item={'method':method,'label':LABELS[method],'units':len(units),'unit_type':manifest['unit_type'],'parameters':int(selection[0]['parameters'])}
        item['clean_input_nmse']=float(np.mean([float(r['clean_input_nmse']) for r in clean if r['method']==method]))
        for metric in measures:
            a=np.array([np.mean([float(r[metric]) for r in selection if r['participant']==u]) for u in units])
            item[metric]=float(a.mean())
            if metric=='nmse':
                arrays[method]=a
                if people:item['ci_low'],item['ci_high']=map(float,np.quantile(a[draw].mean(-1),[.025,.975]))
                else:item['ci_low'],item['ci_high']=None,None
        aggregate.append(item)
    comparisons=[]
    for method in methods:
        if method=='fno':continue
        d=arrays['fno']-arrays[method]
        ci=np.quantile(d[draw].mean(-1),[.025,.975]) if people else [None,None]
        comparisons.append({'comparator':method,'fno_minus_comparator_nmse':float(d.mean()),'ci_low':float(ci[0]) if people else None,'ci_high':float(ci[1]) if people else None,'relative_reduction_percent':float(100*(1-arrays['fno'].mean()/arrays[method].mean())),'unit_type':manifest['unit_type'],'interval_scope':'conditional participant bootstrap' if people else 'descriptive epoch means; donor identities unavailable; no population interval'})
    result={'manifest':manifest,'aggregate':aggregate,'comparisons':comparisons}
    write_json(folder/'summary.json',result)
    with (folder/'summary.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,list(aggregate[0]));w.writeheader();w.writerows(aggregate)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);a=p.parse_args();root=a.results
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary={}
    for folder in root.iterdir():
        if folder.is_dir() and (folder/'evaluation_manifest.json').exists():summary[folder.name]=summarize(folder)
    completion=json.loads((root/'completion.json').read_text());development=completion['development']
    title='Diversification infrastructure smoke test - validation only' if development else 'EEG operator diversification results'
    lines=['# '+title,'','No results are pooled across datasets. SAM40/PhysioNet use participant-level units; EEGdenoiseNet uses reference-epoch units and has no donor-population confidence interval.','']
    if development:lines+=['**This is a short validation-only execution check. It is not the full experiment and does not establish performance on either new test set.**','']
    figs=root/'figures';figs.mkdir(exist_ok=True)
    for name,s in summary.items():
        m=s['manifest'];lines+=['## '+name,'',m['evaluation'],'',f"Units: {s['aggregate'][0]['units']} {m['unit_type']}; views: {m['evaluation_views']}.",'','| Method | NMSE | SNR gain dB | Correlation | Parameters |','| --- | ---: | ---: | ---: | ---: |']
        for r in s['aggregate']:lines.append(f"| {r['label']} | {r['nmse']:.4f} | {r['snr_improvement_db']:.2f} | {r['correlation']:.3f} | {r['parameters']} |")
        lines+=['','Clean-input distortion is recorded separately in `clean_input_metrics.csv`. Higher denoising scores do not by themselves establish preservation of uncorrupted EEG.','']
        kept=[r for r in s['aggregate'] if r['method']!='zero'];fig,ax=plt.subplots(figsize=(8,4.6))
        for y,r in enumerate(kept):
            ax.barh(y,r['nmse'],color='#be123c' if r['method']=='fno' else '#0f766e' if r['method']=='cnn_fair' else '#557c95')
            if r['ci_low'] is not None:ax.errorbar(r['nmse'],y,xerr=[[max(0,r['nmse']-r['ci_low'])],[max(0,r['ci_high']-r['nmse'])]],fmt='none',ecolor='#233f50',capsize=2)
        ax.set_yticks(range(len(kept)),[r['label'] for r in kept]);ax.invert_yaxis();ax.set_xlabel('Mean normalized reconstruction error (lower is better)');ax.set_title(('VALIDATION SMOKE TEST: ' if development else '')+name);ax.spines[['top','right']].set_visible(False);fig.tight_layout()
        for suffix in ['pdf','png']:fig.savefig(figs/f'{name}_comparison.{suffix}',dpi=300,bbox_inches='tight')
        plt.close(fig)
        # Noise/severity curves retain all conditions, including unfavorable ones.
        kinds=list(dict.fromkeys(r['kind'] for r in csv.DictReader((root/name/'participant_metrics.csv').open())))
        rr=list(csv.DictReader((root/name/'participant_metrics.csv').open()));fig,axes=plt.subplots(1,len(kinds),figsize=(5*len(kinds),3.5),squeeze=False)
        for ax,kind in zip(axes[0],kinds):
            for method in ['identity','hampel_wiener','cnn','cnn_fair','fno']:
                levels=sorted({float(r['snr_db']) for r in rr if r['kind']==kind})
                vals=[np.mean([float(r['nmse']) for r in rr if r['method']==method and r['kind']==kind and float(r['snr_db'])==level]) for level in levels]
                if all(np.isfinite(vals)):ax.plot(levels,vals,'o-',label=LABELS[method],ms=3)
            ax.set_title(kind);ax.set_xlabel('Input SNR dB');ax.set_ylabel('NMSE');ax.grid(alpha=.15);ax.legend(fontsize=7)
        fig.tight_layout()
        for suffix in ['pdf','png']:fig.savefig(figs/f'{name}_severity.{suffix}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    write_json(root/'combined_summary.json',summary);(root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('Tables and figures:',root.resolve())


if __name__=='__main__':main()
