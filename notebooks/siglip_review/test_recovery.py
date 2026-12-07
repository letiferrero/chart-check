"""CPU-only evidence/recovery checks; no downloads, GPU, training or cloud calls."""
from pathlib import Path
import importlib.util,json,hashlib
import numpy as np
import pandas as pd
import pytest
P=Path(__file__).parent
spec=importlib.util.spec_from_file_location('workflow',P/'workflow.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)

def test_exact_protocol_and_transfer():
    frame,syn,val=w.frames()
    assert len(frame[frame.split=='test'])==500
    assert len(syn)==10000 and len(val)==1858
    provenance=w.read(P/'results/synthetic_only/provenance.json')
    done=w.read(P/'results/sequential_10k_real_20261203/real_adaptation/COMPLETE.json')
    assert provenance['identity']['checkpoint_sha256']==done['initialization_sha256']

def test_binary_metrics_match_confusions():
    from sklearn.metrics import f1_score
    for path in ['synthetic_only/metrics.json','real_only_20261203/final_test/finetuned_last_two_binary_metrics.json','sequential_10k_real_20261203/final_test/binary_selected_metrics.json']:
        m=w.read(P/'results'/path)['binary'];cm=np.array(m['confusion_matrix'])
        y=np.repeat([0,0,1,1],cm.ravel());p=np.repeat([0,1,0,1],cm.ravel())
        assert len(y)==500
        assert f1_score(y,p,average='macro')==pytest.approx(m['macro_f1'])

def test_ranking_denominators_and_gating():
    r=pd.read_csv(P/'results/ranking_metrics.csv')
    np.testing.assert_allclose(r.rate,r.successes/r.denominator)
    for tag in ['A','B','C']:
        z=r[r.experiment==tag].set_index(['view','metric'])
        for metric in r.metric.unique():
            c=z.loc[('conditional',metric)];p=z.loc[('pipeline',metric)]
            assert c.denominator==p.denominator
            assert c.successes>=p.successes

def test_no_accidental_download():
    with pytest.raises(RuntimeError,match='Explicit'):
        w.retrieve_saved_file('not-an-object','/tmp/not-written')
    with pytest.raises(RuntimeError,match='Explicit'):
        w.reproduce('prepare','/tmp/not-written','/tmp/no-data','/tmp/no-cache','/tmp/no-workspace')

def test_portable_embeddings_reject_corruption_and_wrong_ids(tmp_path,monkeypatch):
    frame=pd.DataFrame({'image_id':['x','y'],'is_misleading':[0,1],'misleader':[[],['3d']]})
    labels=w.read(P/'protocol/labels.json');targets=np.zeros((2,13),np.float32);targets[1,[0,1]]=1
    archive=tmp_path/'pool.npz'
    np.savez_compressed(archive,features=np.zeros((2,768),np.float32),targets=targets,image_ids=np.array(['x','y']))
    original=w.read;state={'sha256':w.digest(archive)}
    monkeypatch.setattr(w,'frames',lambda:(frame,frame,frame))
    monkeypatch.setattr(w,'read',lambda p:{'object':state} if Path(p).name=='cloud_manifest.json' else original(p))
    features,y,_=w.load_pooled_archive(archive,'synthetic','train','object')
    assert features.shape==(2,768)
    archive.write_bytes(archive.read_bytes()+b'corrupt')
    with pytest.raises(AssertionError):w.load_pooled_archive(archive,'synthetic','train','object')
    np.savez_compressed(archive,features=features,targets=targets,image_ids=np.array(['y','x']))
    state['sha256']=w.digest(archive)
    with pytest.raises(AssertionError):w.load_pooled_archive(archive,'synthetic','train','object')
