"""Real-only SigLIP: saved real split, frozen-head warm-up, last-two-block fine-tuning.

CLI: real_only.py split|preflight|prepare|train|test|status
No split is generated and no test examples are decoded before explicit final evaluation.
"""
from pathlib import Path
import argparse, copy, fcntl, hashlib, json, math, os, random, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_from_disk
from PIL import Image
from transformers import AutoImageProcessor, SiglipVisionModel
from metrics import evaluate
from run import copy_to_drive

HOME = Path('/home/jupyter')
ROOT = HOME / 'siglip_runs_20261202' / 'real_only_20261203'
SPLIT_FILE = ROOT / 'protocol' / 'team_real_split.csv'
REAL = HOME / 'siglip_data/raw_data/real/hf_dataset'
CACHE = HOME / 'siglip_real_only_cache_20261203'
MODEL_ID = 'google/siglip-base-patch16-384'
REVISION = '41aec1c83b32e0a6fca20ad88ba058aa5b5ea394'
CLASSES = ['3d', 'discretized continuous variable', 'dual axis', 'inappropriate axis range',
           'inappropriate item order', 'inappropriate use of line chart', 'inappropriate use of pie chart',
           'inconsistent binning size', 'inconsistent tick intervals', 'inverted axis',
           'misrepresentation', 'truncated axis']
CONFIG = dict(model_id=MODEL_ID, revision=REVISION, seed=42, prefix_blocks=list(range(10)),
              trainable_blocks=[10, 11], prefix_storage_dtype='float16', compute_dtype='float32',
              heads='dropout_0.1_then_linear_768_13', fine_batch_size=8, accumulation=4,
              warmup_batch_size=64, warmup_lr=1e-3, encoder_lr=5e-6, heads_lr=5e-5,
              weight_decay=1e-4, max_epochs=50, patience=20, gradient_clip_norm=1.,
              thresholds=0.5, selection='real_validation.binary.macro_f1',
              secondary_checkpoint='real_validation.categories_on_true_misleading.macro_f1_all_12',
              category_positive_weights='sqrt(negative/positive), clipped [1,5], training only',
              preprocessing='white alpha composite; official SigLIP processor; no chart-changing augmentation',
              training_domain='real_only', initialization='original pretrained SigLIP; no synthetic-adapted checkpoints')


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)); tmp.replace(path)


def publish(path):
    copy_to_drive(path, 'real_only_20261203/' + str(path.relative_to(ROOT)))


def seed_all():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.cuda.manual_seed_all(42); torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def read_split(path):
    """Require stable original row IDs; counts alone cannot identify a shared split."""
    if not path.is_file():
        raise FileNotFoundError(f'Saved real split is required before training: {path}. CSV columns: image_id,split; original IDs real/<original_split>/<original_index>. Do not invent a random split.')
    frame = pd.read_csv(path, dtype=str)
    assert {'image_id', 'split'} <= set(frame.columns)
    frame = frame[['image_id', 'split']].copy()
    assert frame.notna().all().all() and frame.image_id.is_unique
    assert set(frame.split) == {'train', 'validation', 'test'}
    original = frame.image_id.str.extract(r'^real/(train|validation|test)/(\d+)$')
    assert original.notna().all().all(), 'IDs must preserve original partition and row index.'
    frame['original_split'] = original[0]
    frame['original_index'] = original[1].astype(int)
    assert frame.groupby('split').size().to_dict() in [
        {'train': 1708, 'validation': 396, 'test': 500},
        {'train': 1708, 'validation': 395, 'test': 500}]
    # The known problematic original image stays excluded, independent of any new role.
    bad = frame.image_id == 'real/validation/34'
    assert not (bad & (frame.split != 'validation')).any(), 'Known excluded image unexpectedly moved into another split.'
    frame = frame.loc[~bad].reset_index(drop=True)
    assert frame.groupby('split').size().to_dict() == {'train': 1708, 'validation': 395, 'test': 500}
    expected = {f'real/{s}/{i}' for s,n in [('train',131),('validation',396),('test',2077)] for i in range(n)} - {'real/validation/34'}
    assert set(frame.image_id) == expected, 'Manifest must cover exactly the usable original real dataset.'
    assert set(frame.loc[frame.split == 'validation', 'image_id']) == {f'real/validation/{i}' for i in range(396) if i != 34}, 'Original validation membership must remain fixed.'
    return frame



def create_split():
    """One fixed multilabel-stratified holdout; preserve original validation membership."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    if SPLIT_FILE.exists():
        read_split(SPLIT_FILE); print('Existing locked real split reused.');return
    raw=load_from_disk(str(REAL)); records=[]
    for original_split,n in [('train',131),('validation',396),('test',2077)]:
        assert len(raw[original_split])==n
        annotations=raw[original_split].select_columns(['misleader'])['misleader']
        for i,labels in enumerate(annotations):
            assert set(labels)<=set(CLASSES)
            records.append(dict(image_id=f'real/{original_split}/{i}',original_split=original_split,
                                original_index=i,misleader=list(labels),is_misleading=int(bool(labels))))
    frame=pd.DataFrame(records)
    eligible=frame[frame.original_split!='validation'].reset_index(drop=True)
    y=targets(eligible).astype(int);strata=np.column_stack([y,1-y[:,0]])
    splitter=MultilabelStratifiedShuffleSplit(n_splits=1,test_size=500,random_state=42)
    train_idx,test_idx=next(splitter.split(np.zeros((len(y),1)),strata))
    mask=np.zeros(len(y),bool);mask[test_idx]=True
    initial_size=int(mask.sum());desired=strata.sum(0)*500/len(y)
    # Iterative stratification can differ by a few examples in cardinality.
    # Repair deterministically using labels only, never model scores.
    while int(mask.sum())!=500:
        remove=mask.sum()>500;candidates=np.flatnonzero(mask if remove else ~mask)
        current=strata[mask].sum(0);direction=-1 if remove else 1
        costs=np.abs((current[None,:]+direction*strata[candidates])-desired).sum(1)
        if not remove:
            train_counts=strata[~mask].sum(0)
            valid=((train_counts[None,:]-strata[candidates])[:,:13]>0).all(1)
            costs=np.where(valid,costs,np.inf)
        assert np.isfinite(costs).any(), 'Cannot repair cardinality while retaining training labels.'
        chosen=candidates[int(np.argmin(costs))];mask[chosen]=not remove
    role_by_id=dict(zip(eligible.image_id,np.where(mask,'test','train')))
    frame['split']=[role_by_id.get(i,'validation') for i in frame.image_id]
    SPLIT_FILE.parent.mkdir(parents=True,exist_ok=True)
    temporary=SPLIT_FILE.with_suffix('.csv.part')
    frame[['image_id','split']].to_csv(temporary,index=False);read_split(temporary);temporary.replace(SPLIT_FILE)
    atomic_json(ROOT/'protocol/split_method.json',dict(seed=42,algorithm='iterative multilabel stratified shuffle split',
        exact_test_size=500,initial_test_size=initial_size,cardinality_repair='minimal total label-count deviation; deterministic ties',
        original_validation_preserved=True,source_partitions=['original real train','original real test'],
        exact_teammate_membership=False,synthetic_images_used=0,test_used_for_model_selection=False,
        reference='https://github.com/trent-b/iterative-stratification'))
    publish(SPLIT_FILE);publish(ROOT/'protocol/split_method.json')
    print('REAL_SPLIT_SAVED: train 1708; validation 396 (395 usable); test 500.',flush=True)


def load_protocol():
    frame = read_split(SPLIT_FILE)
    raw = load_from_disk(str(REAL))
    rows = []
    for r in frame.itertuples():
        # Select metadata only; no image decoding, including for test.
        annotation = raw[r.original_split].select_columns(['misleader'])[r.original_index]['misleader']
        assert set(annotation) <= set(CLASSES)
        rows.append(list(annotation))
    frame['misleader'] = rows
    frame['is_misleading'] = [int(bool(x)) for x in rows]
    frame['source'] = 'real'
    return frame, raw


def targets(frame):
    y = np.zeros((len(frame), 13), np.float32)
    for i, r in enumerate(frame.itertuples()):
        y[i, 0] = r.is_misleading
        for label in r.misleader: y[i, 1 + CLASSES.index(label)] = 1
    assert np.array_equal(y[:, 0] > 0, y[:, 1:].any(axis=1))
    return y


def fingerprint(frame):
    return hashlib.sha256((frame.to_json(orient='records') + json.dumps(CONFIG, sort_keys=True)).encode()).hexdigest()


def preflight():
    seed_all()
    frame, _ = load_protocol()
    assert torch.cuda.is_available(), 'CUDA GPU required for this training configuration.'
    assert torch.cuda.get_device_capability()[0] >= 6
    y = targets(frame[frame.split == 'train'])
    assert set(np.unique(y[:,0])) == {0,1}
    counts = y[:,1:].sum(0)
    assert (counts > 0).all(), 'Training split lacks at least one category; discuss before launching.'
    ROOT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    protocol = ROOT / 'protocol/real_manifest.jsonl'
    text = frame.to_json(orient='records',lines=True)
    if protocol.exists(): assert protocol.read_text() == text, 'Do not change membership within an existing run.'
    else: protocol.write_text(text)
    cfg = dict(CONFIG, category_order=CLASSES, protocol_sha256=sha(protocol), team_split_sha256=sha(SPLIT_FILE),
               actual_sizes=frame.groupby('split').size().to_dict(), torch_version=str(torch.__version__), exact_teammate_membership=False,
               real_validation_34_excluded=True, test_used_for_tuning=False,
               previous_test_repurposed_for_training=True,
               comparison_note='New real-only protocol; original synthetic-trained 2077-image test scores are not directly comparable.')
    cfgpath = ROOT / 'config.json'
    if cfgpath.exists(): assert json.loads(cfgpath.read_text()) == cfg
    else: atomic_json(cfgpath, cfg)
    summary = []
    for role in ['train','validation','test']:
        yrole=targets(frame[frame.split==role])
        summary.append(dict(split=role, images=len(yrole), misleading=int(yrole[:,0].sum()),
                            category_positive_counts=dict(zip(CLASSES,yrole[:,1:].sum(0).astype(int).tolist()))))
    atomic_json(ROOT/'protocol/category_support.json',summary)
    for p in [SPLIT_FILE, protocol, cfgpath, ROOT/'protocol/category_support.json']: publish(p)
    print('PREFLIGHT_PASSED', cfg['actual_sizes'], torch.cuda.get_device_name(0), flush=True)
    return frame


class Tail(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.blocks = nn.ModuleList(list(base.encoder.layers[-2:]))
        self.norm = base.post_layernorm
        self.pooler = base.head
        self.heads = nn.Sequential(nn.Dropout(.1), nn.Linear(768,13))
    def forward(self, x):
        for block in self.blocks:
            out = block(x, attention_mask=None)
            x = out[0] if isinstance(out,tuple) else out
        return self.heads(self.pooler(self.norm(x)))


def base_model():
    return SiglipVisionModel.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True,attn_implementation='eager')


def prepare():
    frame=preflight(); frame,raw=load_protocol()
    seed_all()
    base=base_model().cuda().eval().requires_grad_(False)
    processor=AutoImageProcessor.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True)
    began=time.perf_counter(); done=0
    for role in ['train','validation']:
        rows=frame[frame.split==role].reset_index(drop=True); signature=fingerprint(rows)
        marker=CACHE/f'{role}.json'; path=CACHE/f'{role}_tokens.npy'; pooled_path=CACHE/f'{role}_pooled.npy'
        progress=CACHE/f'{role}_progress.json'
        if marker.exists():
            info=json.loads(marker.read_text()); assert info['fingerprint']==signature
            assert np.load(path,mmap_mode='r').shape==(len(rows),576,768)
            assert np.load(pooled_path,mmap_mode='r').shape==(len(rows),768)
            print('Reused verified real-only cache:',role,flush=True);continue
        start=0
        if progress.exists():
            info=json.loads(progress.read_text());assert info['fingerprint']==signature;start=info['next_index']
            tokens=np.load(path,mmap_mode='r+'); pooled=np.load(pooled_path,mmap_mode='r+')
        else:
            tokens=np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=(len(rows),576,768))
            pooled=np.lib.format.open_memmap(pooled_path,mode='w+',dtype=np.float32,shape=(len(rows),768))
        for off in range(start,len(rows),8):
            subset=rows.iloc[off:off+8]; images=[]
            for r in subset.itertuples():
                image=raw[r.original_split][r.original_index]['image']
                rgba=image.convert('RGBA')
                images.append(Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB'))
            inputs=processor(images=images,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                hidden=base.embeddings(inputs['pixel_values'])
                for block in base.encoder.layers[:-2]:
                    out=block(hidden,attention_mask=None);hidden=out[0] if isinstance(out,tuple) else out
                cached=hidden.half().cpu().numpy()
                for block in base.encoder.layers[-2:]:
                    out=block(hidden,attention_mask=None);hidden=out[0] if isinstance(out,tuple) else out
                features=base.head(base.post_layernorm(hidden)).float().cpu().numpy()
            assert np.isfinite(cached).all() and np.isfinite(features).all()
            end=off+len(subset);tokens[off:end]=cached;pooled[off:end]=features
            tokens.flush();pooled.flush()
            atomic_json(progress,dict(fingerprint=signature,next_index=end));done+=len(subset)
            if off % 128 == 0:
                seconds=time.perf_counter()-began
                print(f'Caching {role}: {end}/{len(rows)}; measured {done/max(seconds,1e-6):.2f} images/sec',flush=True)
        atomic_json(marker,dict(fingerprint=signature,image_ids=rows.image_id.tolist(),shape=list(tokens.shape),prefix_blocks=list(range(10))))
        portable=ROOT/'features'/f'{role}_pooled.npz';portable.parent.mkdir(exist_ok=True)
        with portable.with_suffix('.npz.part').open('wb') as stream:
            np.savez_compressed(stream,features=np.asarray(pooled),targets=targets(rows),image_ids=rows.image_id.to_numpy(dtype=str))
        portable.with_suffix('.npz.part').replace(portable);publish(portable)
        meta=ROOT/'cache_metadata'/marker.name;meta.parent.mkdir(exist_ok=True)
        import shutil
        shutil.copy2(marker,meta);publish(meta)
    atomic_json(ROOT/'PREPARATION_COMPLETE.json',dict(test_images_decoded=False,seconds=time.perf_counter()-began))
    publish(ROOT/'PREPARATION_COMPLETE.json')
    print('REAL_ONLY_PREPARATION_COMPLETE',flush=True)


class RealCache(torch.utils.data.Dataset):
    def __init__(self,frame,role,pooled=False):
        rows=frame[frame.split==role].reset_index(drop=True)
        info=json.loads((CACHE/f'{role}.json').read_text());assert info['fingerprint']==fingerprint(rows)
        assert info['image_ids']==rows.image_id.tolist()
        self.x=np.load(CACHE/f'{role}_{"pooled" if pooled else "tokens"}.npy',mmap_mode='r')
        self.y=targets(rows)
    def __len__(self):return len(self.y)
    def __getitem__(self,i):return torch.from_numpy(np.array(self.x[i],np.float32)),torch.from_numpy(self.y[i])


def positive_weights(y):
    pos=y[y[:,0]>0,1:]; count=pos.sum(0)
    assert (count>0).all()
    return torch.tensor(np.sqrt((len(pos)-count)/count).clip(1,5),device='cuda',dtype=torch.float32)


def loss_fn(logits,y,weight):
    binary=nn.functional.binary_cross_entropy_with_logits(logits[:,0],y[:,0])
    mask=y[:,0]>0
    category=nn.functional.binary_cross_entropy_with_logits(logits[mask,1:],y[mask,1:],pos_weight=weight) if mask.any() else logits[:,1:].sum()*0
    return binary+category


def checkpoint(path,payload):
    tmp=path.with_suffix('.pt.part');torch.save(payload,tmp);tmp.replace(path);publish(path)


def probabilities(model,loader):
    model.eval();out=[]
    with torch.inference_mode():
        for x,_ in loader:out.append(torch.sigmoid(model(x.cuda())).cpu().numpy())
    return np.concatenate(out)


def fit_stage(stage,frame):
    directory=ROOT/stage;directory.mkdir(exist_ok=True)
    if (directory/'COMPLETE.json').exists():print('Already complete:',stage,flush=True);return
    seed_all(); warm=stage=='head_warmup'
    training=RealCache(frame,'train',pooled=warm); validation=RealCache(frame,'validation',pooled=warm)
    batch=64 if warm else 8; accumulation=1 if warm else 4
    generator=torch.Generator().manual_seed(42)
    tl=DataLoader(training,batch_size=batch,shuffle=True,generator=generator,num_workers=0)
    vl=DataLoader(validation,batch_size=batch,shuffle=False,num_workers=0)
    if warm:
        model=nn.Sequential(nn.Dropout(.1),nn.Linear(768,13)).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    else:
        base=base_model();model=Tail(base).cuda();del base
        previous=torch.load(ROOT/'head_warmup/best_binary.pt',map_location='cpu',weights_only=False)
        model.heads.load_state_dict(previous['model_state_dict'])
        backbone=[p for n,p in model.named_parameters() if not n.startswith('heads.')]
        optimizer=torch.optim.AdamW([dict(params=backbone,lr=5e-6),dict(params=model.heads.parameters(),lr=5e-5)],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=5,min_lr=1e-7)
    weights=positive_weights(training.y); history=[];best=-1.;best_category=-1.;stale=0;start=1
    if (directory/'last.pt').exists():
        old=torch.load(directory/'last.pt',map_location='cpu',weights_only=False)
        assert old['split_sha256']==sha(SPLIT_FILE) and old['config']==CONFIG
        model.load_state_dict(old['model_state_dict']);optimizer.load_state_dict(old['optimizer_state_dict']);scheduler.load_state_dict(old['scheduler_state_dict'])
        history=old['history'];best=old['best_binary'];best_category=old['best_category'];stale=old['stale'];start=old['epoch']+1
        random.setstate(old['python_rng']);np.random.set_state(old['numpy_rng']);torch.set_rng_state(old['torch_rng']);torch.cuda.set_rng_state_all(old['cuda_rng']);generator.set_state(old['loader_rng'])
    print('TRAINING_STARTED',stage,'trainable parameters',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    for epoch in range(start,51):
        if stale>=20:break
        began=time.perf_counter();model.train();optimizer.zero_grad(set_to_none=True);total=0.
        for step,(x,y) in enumerate(tl):
            x=x.cuda();y=y.cuda();logits=model(x);loss=loss_fn(logits,y,weights);assert torch.isfinite(loss)
            window_start=(step//accumulation)*accumulation
            window_length=min(accumulation,len(tl)-window_start)
            (loss/window_length).backward()
            if (step+1)%accumulation==0 or step+1==len(tl):
                nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();optimizer.zero_grad(set_to_none=True)
            total+=float(loss.detach())*len(y)
        preds=probabilities(model,vl);result=evaluate(validation.y,preds,CLASSES)
        score=result['binary']['macro_f1'];category=result['categories_on_true_misleading']['macro_f1_all_12']
        improved=score>best+1e-8;improved_category=category>best_category+1e-8
        stale=0 if improved else stale+1;best=max(best,score);best_category=max(best_category,category)
        scheduler.step(score)
        row=dict(epoch=epoch,train_loss=total/len(training),binary_macro_f1=score,category_macro_f1=category,
                 hit_at_1=result['categories_on_true_misleading']['hit_at_1'],compute_seconds=time.perf_counter()-began,
                 learning_rates=[g['lr'] for g in optimizer.param_groups])
        history.append(row)
        saved=dict(epoch=epoch,model_state_dict=model.state_dict(),config=CONFIG,stage=stage,split_sha256=sha(SPLIT_FILE),
                   category_order=CLASSES,validation_metrics=result,best_binary=best,best_category=best_category,stale=stale,
                   optimizer_state_dict=optimizer.state_dict(),scheduler_state_dict=scheduler.state_dict(),history=history,
                   python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all(),loader_rng=generator.get_state())
        checkpoint(directory/'last.pt',saved)
        compact={k:saved[k] for k in ['epoch','model_state_dict','config','stage','split_sha256','category_order','validation_metrics']}
        checkpoint(directory/f'epoch_{epoch:03d}.pt',compact)
        if improved:checkpoint(directory/'best_binary.pt',compact)
        if improved_category:checkpoint(directory/'best_categories.pt',compact)
        atomic_json(directory/'history.json',history);publish(directory/'history.json')
        elapsed=time.perf_counter()-began
        print(f'{stage} epoch={epoch} binary_macro_F1={score:.4f} category_macro_F1={category:.4f} stale={stale}/20 full_epoch_minutes={elapsed/60:.2f} max_remaining_minutes={(50-epoch)*elapsed/60:.1f}',flush=True)
    atomic_json(directory/'COMPLETE.json',dict(epochs_completed=len(history),best_binary_macro_f1=best,best_category_macro_f1=best_category,test_evaluated=False))
    publish(directory/'COMPLETE.json')
    del model,optimizer;torch.cuda.empty_cache()


def train():
    with (ROOT/'training.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frame=preflight()
        assert (ROOT/'PREPARATION_COMPLETE.json').exists(), 'Run prepare first.'
        fit_stage('head_warmup',frame)
        fit_stage('finetuned_last_two',frame)
        atomic_json(ROOT/'TRAINING_COMPLETE.json',dict(test_evaluated=False,next_step='Review validation and explicitly run final testing on the locked 500-image real test set.'))
        publish(ROOT/'TRAINING_COMPLETE.json')
        print('REAL_ONLY_TRAINING_COMPLETE; checkpoints verified on shared Drive; test untouched.',flush=True)


def status():
    for stage in ['head_warmup','finetuned_last_two']:
        p=ROOT/stage/'history.json';history=json.loads(p.read_text()) if p.exists() else []
        print(stage,history[-1] if history else 'not started', 'complete' if (ROOT/stage/'COMPLETE.json').exists() else '')


def final_test():
    """Explicit endpoint: evaluate preselected checkpoints, never select using test scores."""
    assert (ROOT/'TRAINING_COMPLETE.json').exists(), 'Finish both training stages before testing.'
    frame,raw=load_protocol();rows=frame[frame.split=='test'].reset_index(drop=True)
    assert len(rows)==500
    selections={f'{stage}_{criterion}':ROOT/stage/f'best_{criterion}.pt'
                for stage in ['head_warmup','finetuned_last_two'] for criterion in ['binary','categories']}
    signature={name:sha(path) for name,path in selections.items()}
    complete=ROOT/'final_test/COMPLETE.json'
    if complete.exists():
        previous=json.loads(complete.read_text())
        assert previous['checkpoint_sha256']==signature and previous['split_sha256']==sha(SPLIT_FILE)
        print('Reused completed test evaluation; checkpoint and split hashes match.');return
    seed_all();base=base_model().cuda().eval().requires_grad_(False)
    processor=AutoImageProcessor.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True)
    models={}
    for name,path in selections.items():
        saved=torch.load(path,map_location='cpu',weights_only=False)
        assert saved['split_sha256']==sha(SPLIT_FILE) and saved['category_order']==CLASSES
        if saved['stage']=='head_warmup':model=nn.Sequential(nn.Dropout(.1),nn.Linear(768,13)).cuda()
        else:model=Tail(copy.deepcopy(base)).cuda()
        model.load_state_dict(saved['model_state_dict']);model.eval().requires_grad_(False);models[name]=model
    predicted={name:[] for name in models}
    with torch.inference_mode():
        for start in range(0,len(rows),8):
            images=[]
            for r in rows.iloc[start:start+8].itertuples():
                rgba=raw[r.original_split][r.original_index]['image'].convert('RGBA')
                images.append(Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB'))
            inputs=processor(images=images,return_tensors='pt').to('cuda')
            hidden=base.embeddings(inputs['pixel_values'])
            for block in base.encoder.layers[:-2]:
                out=block(hidden,attention_mask=None);hidden=out[0] if isinstance(out,tuple) else out
            prefix=hidden.half().float()
            for block in base.encoder.layers[-2:]:
                out=block(hidden,attention_mask=None);hidden=out[0] if isinstance(out,tuple) else out
            pooled=base.head(base.post_layernorm(hidden))
            for name,model in models.items():
                x=pooled if name.startswith('head_warmup_') else prefix
                predicted[name].append(torch.sigmoid(model(x)).cpu().numpy())
    results=ROOT/'final_test';results.mkdir(exist_ok=True)
    for name,chunks in predicted.items():
        probability=np.concatenate(chunks);assert probability.shape==(500,13) and np.isfinite(probability).all()
        path=results/f'{name}_metrics.json';atomic_json(path,evaluate(targets(rows),probability,CLASSES));publish(path)
        table=rows[['image_id','split','source','misleader','is_misleading']].copy()
        table['probability_misleading']=probability[:,0]
        for k,category in enumerate(CLASSES):table['p_'+category]=probability[:,k+1]
        path=results/f'{name}_predictions.jsonl';table.to_json(path,orient='records',lines=True);publish(path)
    atomic_json(complete,dict(test_images=500,checkpoint_sha256=signature,split_sha256=sha(SPLIT_FILE),
                            selection='validation only; binary and category-selected checkpoints labeled separately',
                            previous_test_repurposed=True,test_used_for_tuning=False))
    publish(complete);print('REAL_ONLY_FINAL_TEST_COMPLETE; all four preselected checkpoint reports saved.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['split','preflight','prepare','train','test','status']);args=parser.parse_args()
    if args.action=='split':create_split()
    elif args.action=='preflight':preflight()
    elif args.action=='prepare':prepare()
    elif args.action=='train':train()
    elif args.action=='test':final_test()
    else:status()

