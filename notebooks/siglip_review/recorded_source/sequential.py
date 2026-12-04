"""Pinned 10k synthetic -> real SigLIP adaptation with verified shared backups.

No raw data are downloaded. The fixed real-only split and compatible real prefix
cache are reused. CLI: preflight | prepare | pipeline | status | test.
"""
from pathlib import Path
import argparse
import copy
import fcntl
import hashlib
import json
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor

import real_only as real
from metrics import evaluate
from run import copy_to_drive, partitions

HOME = Path('/home/jupyter')
ROOT = HOME / 'siglip_runs_20261202/sequential_10k_real_20261203'
CACHE = HOME / 'siglip_sequential_10k_cache_20261203'
PACKAGE = Path(__file__).with_name('sequential_protocol')
MANIFEST = PACKAGE / 'manifests/synthetic_train_10k.jsonl'
EXPECTED = '89d9310cf540f18fc3bb9f69b2076c08e7e50846816a54e58e4ca894cc7d3bcf'
STAGES = ['synthetic_head_warmup', 'synthetic_adaptation', 'real_adaptation']
CONFIG = dict(
    experiment='sequential_10k_real_v1', model_id=real.MODEL_ID, revision=real.REVISION,
    seed=42, synthetic_training_images=10000, synthetic_validation_images=1858,
    real_training_images=1708, real_validation_images=395, real_test_images=500,
    synthetic_manifest_sha256=EXPECTED, trainable_blocks=[10, 11],
    prefix_storage_dtype='float16', prefix_blocks=list(range(10)), compute_dtype='float32',
    heads='dropout_0.1_then_linear_768_13', fine_batch_size=8, accumulation=4,
    warmup_batch_size=64, warmup_lr=1e-3, encoder_lr=5e-6, heads_lr=5e-5,
    weight_decay=1e-4, max_epochs=50, patience=20, gradient_clip_norm=1.,
    scheduler='ReduceLROnPlateau(binary_macro_f1, patience=5, factor=0.5)',
    loss='unweighted binary BCE + unweighted conditional category BCE',
    category_loss_on='ground-truth misleading images only', class_weighting=False,
    augmentation=False, oversampling=False, thresholds=0.5,
    selection='binary macro-F1 on the current stage domain validation',
    secondary_checkpoint='category macro-F1, reported separately',
    transfer='binary-selected synthetic checkpoint; retain both heads and trainable encoder tail',
    stage_1_validation='original synthetic val only', stage_2_validation='fixed real validation only',
    test='fixed real-only 500-image holdout; no test selection or threshold tuning',
    preprocessing='white alpha composite; official pinned SigLIP processor',
    checkpoint_retention='last (resumable), best_binary, best_categories, and small per-epoch reports; no duplicate epoch weight archives',
)


def sha(path):
    return real.sha(path)


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    real.atomic_json(path, value)


def publish(path):
    copy_to_drive(path, 'sequential_10k_real_20261203/' + str(path.relative_to(ROOT)))


def seed():
    real.seed_all()


def frames():
    assert sha(MANIFEST) == EXPECTED, 'Shared synthetic membership differs.'
    synthetic = pd.read_json(MANIFEST, lines=True)
    assert len(synthetic) == 10000 and synthetic.image_id.is_unique
    assert synthetic.source.eq('synthetic').all() and synthetic.original_split.eq('train').all()
    synval = partitions()['synthetic_validation']
    assert len(synval) == 1858 and not set(synthetic.image_id) & set(synval.image_id)
    real_frame, raw = real.load_protocol()
    assert real_frame.groupby('split').size().to_dict() == {'train':1708,'validation':395,'test':500}
    return synthetic, synval, real_frame, raw


def protocol_hashes():
    return dict(synthetic_sha256=sha(MANIFEST), real_split_sha256=sha(real.SPLIT_FILE))


def preflight():
    seed()
    assert torch.cuda.is_available(), 'CUDA GPU required.'
    synthetic, synval, real_frame, _ = frames()
    assert set(label for labels in synthetic.misleader for label in labels) == set(real.CLASSES)
    rawroot = HOME / 'siglip_data/raw_data/synthetic'
    missing = [image_id for image_id in list(synthetic.image_id)+list(synval.image_id)
               if not (rawroot/image_id).is_file()]
    assert not missing, f'Original synthetic images missing: {missing[:3]}'
    metadata = {row['image_path']:row for row in json.loads((rawroot/'misviz_synth.json').read_text())}
    for frame, split in [(synthetic,'train'),(synval,'val')]:
        for row in frame.itertuples():
            assert metadata[row.image_id]['split'] == split
            assert sorted(metadata[row.image_id]['misleader']) == sorted(row.misleader)
    # Validate the old real cache against its original provenance, not this new loss.
    for role in ['train','validation']:
        real.RealCache(real_frame, role)
    ROOT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    allocated = sum(path.stat().st_blocks*512 for path in CACHE.glob('*.npy'))
    estimated = (10000+1858)*(576*768*2+768*4)
    assert shutil.disk_usage(HOME).free + allocated > estimated + 3*2**30, 'Insufficient space for temporary prefix cache and checkpoints.'
    config = dict(CONFIG, category_order=real.CLASSES, **protocol_hashes(),
                  real_cache_source=str(real.CACHE), source_sha256=sha(Path(__file__)),
                  torch_version=str(torch.__version__),
                  comparison_limit='Prior real-only run used category weights; it is not a controlled unweighted real-only ablation.')
    config_path = ROOT/'config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config, 'Use a new run folder for changed settings/source.'
    else:
        atomic(config_path, config)
    protocol = ROOT/'protocol'; protocol.mkdir(exist_ok=True)
    for source, name in [(MANIFEST,'synthetic_train_10k.jsonl'),(real.SPLIT_FILE,'team_real_split.csv'),
                         (real.ROOT/'protocol/real_manifest.jsonl','real_manifest.jsonl'),
                         (PACKAGE/'selection_policy.json','selection_policy.json'),
                         (PACKAGE/'labels.json','labels.json')]:
        destination=protocol/name
        if destination.exists(): assert sha(destination)==sha(source)
        else: shutil.copy2(source,destination)
    val_path=protocol/'synthetic_validation.jsonl'
    val_text=synval.to_json(orient='records',lines=True)
    if val_path.exists():assert val_path.read_text()==val_text
    else:val_path.write_text(val_text)
    snapshot=ROOT/'source'/Path(__file__).name;snapshot.parent.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__),snapshot)
    for path in [config_path,snapshot]+list(protocol.iterdir()):publish(path)
    print('SEQUENTIAL_PREFLIGHT_PASSED: fixed 10k synthetic, 1708/395/500 real; unweighted BCE; backups verified.',flush=True)
    return synthetic,synval,real_frame


def cache_signature(frame):
    return hashlib.sha256(json.dumps(dict(ids=frame.image_id.tolist(),model_id=real.MODEL_ID,
        revision=real.REVISION,prefix_blocks=10,dtype='float16',preprocessing=CONFIG['preprocessing']),sort_keys=True).encode()).hexdigest()


def prepare():
    synthetic,synval,_=preflight();seed()
    base=real.base_model().cuda().eval().requires_grad_(False)
    processor=AutoImageProcessor.from_pretrained(real.MODEL_ID,revision=real.REVISION,local_files_only=True)
    for name,frame in [('validation',synval),('train',synthetic)]:
        signature=cache_signature(frame)
        marker=CACHE/f'{name}.json';progress=CACHE/f'{name}_progress.json'
        token_path=CACHE/f'{name}_tokens.npy';pooled_path=CACHE/f'{name}_pooled.npy'
        if marker.exists():
            info=json.loads(marker.read_text());assert info['fingerprint']==signature
            assert np.load(token_path,mmap_mode='r').shape==(len(frame),576,768)
            assert np.load(pooled_path,mmap_mode='r').shape==(len(frame),768)
            print('Reused verified synthetic cache:',name,flush=True);continue
        start=0
        if progress.exists():
            info=json.loads(progress.read_text());assert info['fingerprint']==signature
            start=info['next_index'];tokens=np.load(token_path,mmap_mode='r+');pooled=np.load(pooled_path,mmap_mode='r+')
        else:
            tokens=np.lib.format.open_memmap(token_path,mode='w+',dtype=np.float16,shape=(len(frame),576,768))
            pooled=np.lib.format.open_memmap(pooled_path,mode='w+',dtype=np.float32,shape=(len(frame),768))
        began=time.perf_counter()
        for off in range(start,len(frame),8):
            rows=frame.iloc[off:off+8];images=[]
            for row in rows.itertuples():
                with Image.open(HOME/'siglip_data/raw_data/synthetic'/row.image_id) as image:
                    rgba=image.convert('RGBA')
                images.append(Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB'))
            inputs=processor(images=images,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                hidden=base.embeddings(inputs['pixel_values'])
                for block in base.encoder.layers[:-2]:
                    result=block(hidden,attention_mask=None);hidden=result[0] if isinstance(result,tuple) else result
                cached=hidden.half().cpu().numpy()
                for block in base.encoder.layers[-2:]:
                    result=block(hidden,attention_mask=None);hidden=result[0] if isinstance(result,tuple) else result
                features=base.head(base.post_layernorm(hidden)).float().cpu().numpy()
            assert np.isfinite(cached).all() and np.isfinite(features).all()
            end=off+len(rows);tokens[off:end]=cached;pooled[off:end]=features
            if off % 128 == 0 or end==len(frame):
                tokens.flush();pooled.flush();atomic(progress,dict(fingerprint=signature,next_index=end))
                elapsed=time.perf_counter()-began
                rate=(end-start)/max(elapsed,1e-6)
                print(f'PREPARING {name} {end}/{len(frame)} images; {rate:.2f} images/sec; remaining {(len(frame)-end)/rate/60:.1f} minutes',flush=True)
        info=dict(fingerprint=signature,image_ids=frame.image_id.tolist(),shape=list(tokens.shape),prefix_blocks=10)
        atomic(marker,info)
        portable=ROOT/'features'/f'synthetic_{name}_pooled.npz';portable.parent.mkdir(exist_ok=True)
        with portable.with_suffix('.npz.part').open('wb') as stream:
            np.savez_compressed(stream,features=np.asarray(pooled),targets=real.targets(frame),image_ids=frame.image_id.to_numpy(dtype=str))
        portable.with_suffix('.npz.part').replace(portable);publish(portable)
        meta=ROOT/'cache_metadata'/marker.name;atomic(meta,info);publish(meta)
    marker=ROOT/'PREPARATION_COMPLETE.json';atomic(marker,dict(test_images_decoded=False,**protocol_hashes()));publish(marker)
    print('SEQUENTIAL_PREPARATION_COMPLETE',flush=True)


class SyntheticCache(Dataset):
    def __init__(self,frame,role,pooled=False):
        info=json.loads((CACHE/f'{role}.json').read_text())
        assert info['fingerprint']==cache_signature(frame) and info['image_ids']==frame.image_id.tolist()
        self.x=np.load(CACHE/f'{role}_{"pooled" if pooled else "tokens"}.npy',mmap_mode='r')
        self.y=real.targets(frame)
    def __len__(self):return len(self.y)
    def __getitem__(self,index):
        return torch.from_numpy(np.array(self.x[index],np.float32)),torch.from_numpy(self.y[index])


def loss_fn(logits,targets):
    binary=nn.functional.binary_cross_entropy_with_logits(logits[:,0],targets[:,0])
    mask=targets[:,0]>0
    categories=(nn.functional.binary_cross_entropy_with_logits(logits[mask,1:],targets[mask,1:])
                if mask.any() else logits[:,1:].sum()*0)
    return binary+categories


def save(path,data):
    temporary=path.with_suffix('.pt.part');torch.save(data,temporary);temporary.replace(path);publish(path)


def fit(stage,synthetic,synval,real_frame):
    directory=ROOT/stage;directory.mkdir(exist_ok=True)
    if (directory/'COMPLETE.json').exists():
        assert json.loads((directory/'COMPLETE.json').read_text())['config_sha256']==sha(ROOT/'config.json')
        print('Reusing completed stage:',stage,flush=True);return
    seed();warm=stage=='synthetic_head_warmup';is_real=stage=='real_adaptation'
    if is_real:
        training=real.RealCache(real_frame,'train');validation=real.RealCache(real_frame,'validation')
    else:
        training=SyntheticCache(synthetic,'train',pooled=warm)
        validation=SyntheticCache(synval,'validation',pooled=warm)
    batch=64 if warm else 8;accumulation=1 if warm else 4
    generator=torch.Generator().manual_seed(42)
    tl=DataLoader(training,batch_size=batch,shuffle=True,generator=generator,num_workers=0)
    vl=DataLoader(validation,batch_size=batch,shuffle=False,num_workers=0)
    init_checkpoint=None
    if warm:
        model=nn.Sequential(nn.Dropout(.1),nn.Linear(768,13)).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['warmup_lr'],weight_decay=1e-4)
    else:
        base=real.base_model();model=real.Tail(base).cuda();del base
        previous_stage='synthetic_adaptation' if is_real else 'synthetic_head_warmup'
        previous=ROOT/previous_stage/'best_binary.pt';init_checkpoint=sha(previous)
        saved=torch.load(previous,map_location='cpu',weights_only=False)
        assert saved['config_sha256']==sha(ROOT/'config.json')
        if is_real:model.load_state_dict(saved['model_state_dict'])
        else:model.heads.load_state_dict(saved['model_state_dict'])
        backbone=[p for name,p in model.named_parameters() if not name.startswith('heads.')]
        optimizer=torch.optim.AdamW([
            dict(params=backbone,lr=CONFIG['encoder_lr']),
            dict(params=model.heads.parameters(),lr=CONFIG['heads_lr'])],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',patience=5,factor=.5,min_lr=1e-7)
    history=[];best=-1.;best_category=-1.;stale=0;start=1
    if (directory/'last.pt').exists():
        old=torch.load(directory/'last.pt',map_location='cpu',weights_only=False)
        assert old['config_sha256']==sha(ROOT/'config.json') and old['initialization_sha256']==init_checkpoint
        model.load_state_dict(old['model_state_dict']);optimizer.load_state_dict(old['optimizer_state_dict'])
        scheduler.load_state_dict(old['scheduler_state_dict'])
        history=old['history'];best=old['best_binary'];best_category=old['best_category'];stale=old['stale'];start=old['epoch']+1
        random.setstate(old['python_rng']);np.random.set_state(old['numpy_rng']);torch.set_rng_state(old['torch_rng'])
        torch.cuda.set_rng_state_all(old['cuda_rng']);generator.set_state(old['loader_rng'])
        # A previous interruption may have occurred after saving last but before best.
        for name,field,best_value in [('binary','macro_f1',best),('categories','macro_f1_all_12',best_category)]:
            key='binary' if name=='binary' else 'categories_on_true_misleading'
            if abs(old['validation_metrics'][key][field]-best_value)<1e-8:
                best_path=directory/f'best_{name}.pt'
                if not best_path.exists() or torch.load(best_path,map_location='cpu',weights_only=False)['epoch'] < old['epoch']:
                    save(best_path,{k:old[k] for k in ['epoch','model_state_dict','stage','category_order','validation_metrics','config_sha256','initialization_sha256']})
    print('TRAINING_STARTED',stage,'trainable parameters',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    for epoch in range(start,CONFIG['max_epochs']+1):
        if stale>=CONFIG['patience']:break
        began=time.perf_counter();model.train();optimizer.zero_grad(set_to_none=True);total=0.
        for step,(x,y) in enumerate(tl):
            x=x.cuda();y=y.cuda();logits=model(x);loss=loss_fn(logits,y);assert torch.isfinite(loss)
            # Weight the final partial accumulation window by its true sample count.
            start_sample=(step//accumulation)*accumulation*batch
            window_samples=min(accumulation*batch,len(training)-start_sample)
            (loss*(len(y)/window_samples)).backward()
            if (step+1)%accumulation==0 or step+1==len(tl):
                nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();optimizer.zero_grad(set_to_none=True)
            total+=float(loss.detach())*len(y)
            if not warm and (step+1)%128==0:
                print(f'TRAIN_STEP {stage} epoch={epoch} batch={step+1}/{len(tl)}',flush=True)
        preds=real.probabilities(model,vl);result=evaluate(validation.y,preds,real.CLASSES)
        score=result['binary']['macro_f1'];category=result['categories_on_true_misleading']['macro_f1_all_12']
        improved=score>best+1e-8;improved_category=category>best_category+1e-8
        stale=0 if improved else stale+1;best=max(best,score);best_category=max(best_category,category)
        scheduler.step(score)
        row=dict(epoch=epoch,train_loss=total/len(training),binary_macro_f1=score,category_macro_f1=category,
                 hit_at_1=result['categories_on_true_misleading']['hit_at_1'],compute_seconds=time.perf_counter()-began,
                 validation_domain='real' if is_real else 'synthetic',learning_rates=[g['lr'] for g in optimizer.param_groups])
        history.append(row)
        saved=dict(epoch=epoch,model_state_dict=model.state_dict(),stage=stage,category_order=real.CLASSES,
                   config_sha256=sha(ROOT/'config.json'),initialization_sha256=init_checkpoint,
                   validation_metrics=result,best_binary=best,best_category=best_category,stale=stale,history=history,
                   optimizer_state_dict=optimizer.state_dict(),scheduler_state_dict=scheduler.state_dict(),
                   python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all(),loader_rng=generator.get_state())
        save(directory/'last.pt',saved)
        compact={k:saved[k] for k in ['epoch','model_state_dict','stage','category_order','validation_metrics','config_sha256','initialization_sha256']}
        if improved:save(directory/'best_binary.pt',compact)
        if improved_category:save(directory/'best_categories.pt',compact)
        metric_path=directory/'epochs'/f'{epoch:03d}.json';atomic(metric_path,dict(**row,metrics=result));publish(metric_path)
        atomic(directory/'history.json',history);publish(directory/'history.json')
        elapsed=time.perf_counter()-began
        print(f'EPOCH_COMPLETE {stage} epoch={epoch} binary_macro_F1={score:.4f} category_macro_F1={category:.4f} stale={stale}/20 full_epoch_minutes={elapsed/60:.2f} maximum_remaining_minutes={(CONFIG["max_epochs"]-epoch)*elapsed/60:.1f}',flush=True)
    marker=directory/'COMPLETE.json'
    atomic(marker,dict(epochs_completed=len(history),best_binary_macro_f1=best,best_category_macro_f1=best_category,
                      config_sha256=sha(ROOT/'config.json'),initialization_sha256=init_checkpoint,test_evaluated=False));publish(marker)
    del model,optimizer;torch.cuda.empty_cache()


def final_test():
    assert (ROOT/'TRAINING_COMPLETE.json').exists()
    _,_,frame,raw=frames();rows=frame[frame.split=='test'].reset_index(drop=True)
    paths={name:ROOT/'real_adaptation'/f'best_{name}.pt' for name in ['binary','categories']}
    signature={name:sha(path) for name,path in paths.items()}
    marker=ROOT/'final_test/COMPLETE.json'
    if marker.exists():
        saved=json.loads(marker.read_text());assert saved['checkpoint_sha256']==signature and saved['protocol_hashes']==protocol_hashes()
        print('Reused completed sequential test reports.',flush=True);return
    seed();base=real.base_model().cuda().eval().requires_grad_(False)
    processor=AutoImageProcessor.from_pretrained(real.MODEL_ID,revision=real.REVISION,local_files_only=True)
    models={}
    for name,path in paths.items():
        saved=torch.load(path,map_location='cpu',weights_only=False)
        assert saved['config_sha256']==sha(ROOT/'config.json') and saved['category_order']==real.CLASSES
        model=real.Tail(copy.deepcopy(base));model.load_state_dict(saved['model_state_dict'])
        models[name]=model.cuda().eval().requires_grad_(False)
    predicted={name:[] for name in models}
    with torch.inference_mode():
        for start in range(0,len(rows),8):
            images=[]
            for row in rows.iloc[start:start+8].itertuples():
                rgba=raw[row.original_split][row.original_index]['image'].convert('RGBA')
                images.append(Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB'))
            inputs=processor(images=images,return_tensors='pt').to('cuda');hidden=base.embeddings(inputs['pixel_values'])
            for block in base.encoder.layers[:-2]:
                result=block(hidden,attention_mask=None);hidden=result[0] if isinstance(result,tuple) else result
            prefix=hidden.half().float()
            for name,model in models.items():predicted[name].append(torch.sigmoid(model(prefix)).cpu().numpy())
    directory=ROOT/'final_test';directory.mkdir(exist_ok=True)
    for name,chunks in predicted.items():
        probabilities=np.concatenate(chunks);assert probabilities.shape==(500,13) and np.isfinite(probabilities).all()
        path=directory/f'{name}_selected_metrics.json';atomic(path,evaluate(real.targets(rows),probabilities,real.CLASSES));publish(path)
        table=rows[['image_id','split','source','misleader','is_misleading']].copy();table['probability_misleading']=probabilities[:,0]
        for k,category in enumerate(real.CLASSES):table['p_'+category]=probabilities[:,k+1]
        path=directory/f'{name}_selected_predictions.jsonl';table.to_json(path,orient='records',lines=True);publish(path)
    atomic(marker,dict(test_images=500,checkpoint_sha256=signature,protocol_hashes=protocol_hashes(),
                       checkpoint_selection='stage-2 real validation only; binary and category selections separate',
                       test_used_for_tuning=False));publish(marker)
    print('SEQUENTIAL_FINAL_TEST_COMPLETE; both preselected reports verified on shared Drive.',flush=True)


def pipeline():
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare();synthetic,synval,real_frame,_=frames()
        for stage in STAGES:fit(stage,synthetic,synval,real_frame)
        marker=ROOT/'TRAINING_COMPLETE.json';atomic(marker,dict(stages=STAGES,config_sha256=sha(ROOT/'config.json')));publish(marker)
        final_test()
        print('SEQUENTIAL_PIPELINE_COMPLETE',flush=True)


def status():
    for stage in STAGES:
        path=ROOT/stage/'history.json';history=json.loads(path.read_text()) if path.exists() else []
        print(stage,history[-1] if history else 'not started','complete' if (ROOT/stage/'COMPLETE.json').exists() else '')
    for path in sorted(CACHE.glob('*_progress.json')):print(path.name,json.loads(path.read_text()))
    print('Training complete:',(ROOT/'TRAINING_COMPLETE.json').exists())
    print('Final test complete:',(ROOT/'final_test/COMPLETE.json').exists())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','prepare','pipeline','status','test'])
    args=parser.parse_args()
    {'preflight':preflight,'prepare':prepare,'pipeline':pipeline,'status':status,'test':final_test}[args.action]()

