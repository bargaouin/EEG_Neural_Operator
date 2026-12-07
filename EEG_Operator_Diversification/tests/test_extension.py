import json
from pathlib import Path
import unittest
import numpy as np
import torch
from eeg_operator.data import load_subset,sha256
from eeg_operator.models import make_model,parameter_count
from extension.run import FairCNN,eog_corrupt

ROOT=Path(__file__).resolve().parents[1]


class ExtensionContracts(unittest.TestCase):
    def test_fair_cnn_matches_capacity_and_initial_frontend(self):
        config=json.loads((ROOT/'configs/today.json').read_text())
        for channels in [1,8]:
            cnn=FairCNN(np.ones(channels),config);fno=make_model('fno',np.ones(channels),config)
            self.assertLess(abs(parameter_count(cnn)-parameter_count(fno))/parameter_count(fno),.01)
            x=torch.randn(2,channels,256);x[:,:,90]+=20
            with torch.no_grad():np.testing.assert_allclose(cnn(x).numpy(),fno(x).numpy(),atol=1e-6)

    def test_eegdenoisenet_reference_and_artifact_pools_are_disjoint(self):
        x,ids,phase,meta,splits=load_subset(ROOT/'data/eegdenoisenet_eog_subset.npz')
        self.assertEqual(x.shape,(640,1,256));self.assertFalse(meta['subject_disjoint_claim'])
        self.assertEqual([len(splits[k]) for k in ['train','validation','test']],[384,128,128])
        sets=[set(ids[splits[k]]) for k in ['train','validation','test']]
        self.assertTrue(all(not a&b for i,a in enumerate(sets) for b in sets[i+1:]))
        with np.load(ROOT/'data/eegdenoisenet_eog_artifacts.npz',allow_pickle=False) as z:
            groups=[set(z[k]) for k in ['train','validation','test']]
            self.assertTrue(all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]))
            self.assertEqual(len(set.union(*groups)),len(z['eog']))
            self.assertTrue(np.all(np.std(z['eog'],axis=-1)>1e-8))

    def test_recorded_artifact_mixing_has_requested_snr(self):
        rng=np.random.default_rng(7);reference=rng.normal(size=(12,1,256)).astype(np.float32);pool=rng.normal(size=(30,256)).astype(np.float32)
        for snr in [-7.,-3.,2.]:
            y=eog_corrupt(reference,rng,pool,snr)
            observed=10*np.log10(np.mean(reference**2,axis=(1,2))/np.mean((y-reference)**2,axis=(1,2)))
            np.testing.assert_allclose(observed,snr,atol=1e-5)

    def test_external_cohort_and_original_source_are_vetted(self):
        x,ids,phase,meta,splits=load_subset(ROOT/'data/physionet_mmi_external.npz')
        self.assertEqual(x.shape,(864,8,256));self.assertEqual(len(set(ids)),24)
        self.assertEqual(meta['native_sampling_hz'],160)
        self.assertTrue(np.isfinite(x).all())
        source=json.loads((ROOT/'source_sam40/run_manifest.json').read_text())
        self.assertEqual(source['data_sha256'],sha256(ROOT/'data/sam40_denoising_subset.npz'))
        for name,digest in source['environment']['source_hashes'].items():self.assertEqual(digest,sha256(ROOT/'eeg_operator'/name))


if __name__=='__main__':unittest.main()
