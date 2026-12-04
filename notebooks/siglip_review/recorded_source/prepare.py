"""Download verified public data and cache the frozen encoder prefix once."""
from pathlib import Path
import json, hashlib, shutil, time, subprocess, sys
import numpy as np
import torch
from PIL import Image
from datasets import load_dataset, load_from_disk, Image as HFImage
from transformers import AutoImageProcessor, SiglipVisionModel
from download_synthetic import prepare_synthetic
from run import HOME, CODE, OLD, OUT, CACHE, RAW, partitions, atomic_json, copy_to_drive, seeds, resolve_revision


def data():
    prepare_synthetic(HOME / 'siglip_data')
    destination = RAW / 'real/hf_dataset'
    if not (destination / 'dataset_dict.json').exists():
        # Preserve the published split names and row positions.
        from huggingface_hub import HfApi
        revision = HfApi().dataset_info('UKPLab/misviz').sha
        real = load_dataset('UKPLab/misviz', revision=revision)
        assert {k:len(v) for k,v in real.items()} == {'train':131,'validation':396,'test':2077}
        destination.parent.mkdir(parents=True, exist_ok=True)
        real.save_to_disk(str(destination))
        atomic_json(destination/'source_revision.json',{'dataset':'UKPLab/misviz','revision':revision})
    real = load_from_disk(str(destination))
    return real


def raw_images(frame, real):
    """Only a raw image is sent to SigLIP; identifiers and labels are never inputs."""
    for row in frame.itertuples():
        if row.source == 'synthetic':
            with Image.open(RAW / 'synthetic' / row.image_id) as opened:
                image = opened.convert('RGBA')
        else:
            _, split, index = row.image_id.split('/')
            record = real[split][int(index)]
            assert sorted(record['misleader']) == sorted(row.misleader), 'Category membership differs from the team manifest.'
            image = record['image'].convert('RGBA')
        white = Image.new('RGBA', image.size, 'white')
        yield Image.alpha_composite(white, image).convert('RGB')


def extract(frame, name, real, model, processor, revision):
    assert name != 'real_test', 'Do not touch test images during training preparation.'
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f'{name}_tokens.npy'
    meta = CACHE / f'{name}_tokens.json'
    progress = CACHE / f'{name}_progress.json'
    fingerprint = hashlib.sha256(json.dumps({'ids':frame.image_id.tolist(),'revision':revision,
                        'prefix_blocks':11,'dtype':'float16','white_background':True}, sort_keys=True).encode()).hexdigest()
    if meta.exists():
        assert json.loads(meta.read_text())['fingerprint'] == fingerprint
        print('Validated existing token cache:',name,flush=True)
        return
    start = 0
    if progress.exists():
        state = json.loads(progress.read_text()); assert state['fingerprint'] == fingerprint
        start = state['next_index']; tokens = np.load(path, mmap_mode='r+')
        pooled = np.load(CACHE / f'{name}_pooled.npy',mmap_mode='r+')
    else:
        tokens = np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=(len(frame),576,768))
        pooled = np.lib.format.open_memmap(CACHE / f'{name}_pooled.npy',mode='w+',dtype=np.float32,shape=(len(frame),768))
    started=time.perf_counter()
    for block in range(start,len(frame),128):
        end=min(block+128,len(frame))
        for offset in range(block,end,8):
            rows=frame.iloc[offset:min(offset+8,end)]
            images=list(raw_images(rows,real)); inputs=processor(images=images,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                hidden=model.embeddings(inputs['pixel_values'])
                for layer in model.encoder.layers[:-1]:
                    result=layer(hidden,attention_mask=None)
                    hidden=result[0] if isinstance(result,tuple) else result
                cached=hidden.cpu().numpy().astype(np.float16)
                assert np.isfinite(cached).all()
                result=model.encoder.layers[-1](hidden,attention_mask=None)
                output=result[0] if isinstance(result,tuple) else result
                vectors=model.head(model.post_layernorm(output)).float().cpu().numpy()
            assert vectors.shape==(len(rows),768) and np.isfinite(vectors).all()
            tokens[offset:offset+len(rows)]=cached
            pooled[offset:offset+len(rows)]=vectors
        tokens.flush(); pooled.flush()
        atomic_json(progress,{'fingerprint':fingerprint,'next_index':end})
        elapsed=time.perf_counter()-started
        remaining=(len(frame)-end)/max(end-start,1)*elapsed/60
        print(f'{name}: {end}/{len(frame)} cached; estimated remaining {remaining:.1f} minutes',flush=True)
    meta_data={'fingerprint':fingerprint,'image_ids':frame.image_id.tolist(),'shape':list(tokens.shape),
               'storage_dtype':'float16','compute_dtype':'float32','encoder_revision':revision,
               'prefix_blocks':list(range(11)),'temporary_cache_not_uploaded':True}
    atomic_json(meta,meta_data)
    np.savez_compressed(CACHE / f'{name}_pooled.npz',features=np.asarray(pooled),image_ids=frame.image_id.to_numpy(dtype=str))
    if name in ['train','real_validation']:
        from run import load_old_features
        original=load_old_features(frame,name)
        drift=np.abs(original[:8]-pooled[:8])
        print(name,'maximum pooled feature difference versus saved extraction:',float(drift.max()),flush=True)
        assert np.allclose(original[:8],pooled[:8],atol=0.02,rtol=0.02), 'Unexpected feature drift; investigate before training.'
    copy_to_drive(meta,'cache_metadata/'+meta.name)
    copy_to_drive(CACHE / f'{name}_pooled.npz','features/'+name+'_pooled.npz')
    print('Cache complete and metadata/pooled features verified on Drive:',name,flush=True)


def main():
    seeds(); OUT.mkdir(exist_ok=True)
    allocated = sum(p.stat().st_blocks * 512 for p in CACHE.glob('*') if p.is_file()) if CACHE.exists() else 0
    assert shutil.disk_usage(HOME).free + allocated > 65*2**30, 'Insufficient space for data and token caches.'
    real=data(); frames=partitions()
    synthetic={r['image_path']:r for r in json.loads((RAW/'synthetic/misviz_synth.json').read_text())}
    for name in ['train','synthetic_validation']:
        for row in frames[name].itertuples():
            record=synthetic[row.image_id]
            assert list(record['misleader'])==list(row.misleader)
            assert record['split']==('train' if name=='train' else 'val')
    config=json.loads((OLD/'features/synthetic_train/extraction_config.json').read_text())
    revision=resolve_revision()
    model=SiglipVisionModel.from_pretrained(config['model_id'],revision=revision,attn_implementation='eager').cuda().eval()
    model.requires_grad_(False)
    processor=AutoImageProcessor.from_pretrained(config['model_id'],revision=revision)
    # Validation caches are small and make the frozen training available first.
    for name in ['synthetic_validation','real_validation','train']:
        extract(frames[name],name,real,model,processor,revision)
        if name == 'real_validation' and not (OUT / 'frozen/COMPLETE.json').exists():
            print('Training the frozen two-head classifier before building the large training-token cache.',flush=True)
            subprocess.run([sys.executable,str(CODE/'run.py'),'frozen'],check=True)
        if name == 'real_validation':
            from run import finalize_frozen_synthetic
            finalize_frozen_synthetic()
    atomic_json(OUT/'DATA_READY.json',{'prefix_blocks':11,'test_images_loaded':False,'completed_at_unix':time.time()})
    copy_to_drive(OUT/'DATA_READY.json')
    print('ALL TRAINING CACHES READY. Test images were not decoded.',flush=True)


if __name__=='__main__': main()
