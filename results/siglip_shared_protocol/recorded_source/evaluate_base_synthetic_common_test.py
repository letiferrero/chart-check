"""Evaluate the saved 10k synthetic-stage Base checkpoint on the locked real test.
No training, threshold tuning or checkpoint reselection is performed.
"""
from pathlib import Path
import sys, json, time, subprocess, hashlib, shutil
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoImageProcessor
sys.path.insert(0, '/home/jupyter/siglip_training')
import real_only as real
import sequential as seq
from metrics import evaluate

ROOT = seq.ROOT
DEST = ROOT / 'synthetic_only_common_test'
CHECKPOINT = ROOT / 'synthetic_adaptation/best_binary.pt'
BUCKET = 'gs://valiant-pager-511409-p2-siglip-checkpoints/base_sequential_10k_real_20261203/synthetic_only_common_test'

def sha(path): return real.sha(Path(path))
def atomic(name, value): real.atomic_json(DEST / name, value)

def main():
    real.seed_all()
    assert torch.cuda.is_available()
    config = json.loads((ROOT/'config.json').read_text())
    assert config['synthetic_training_images'] == 10000
    assert config['model_id'] == real.MODEL_ID and config['revision'] == real.REVISION
    assert sha(ROOT/'protocol/synthetic_train_10k.jsonl') == seq.EXPECTED
    assert sha(ROOT/'protocol/team_real_split.csv') == config['real_split_sha256']
    assert sha(real.SPLIT_FILE) == config['real_split_sha256']
    synthetic = pd.read_json(ROOT/'protocol/synthetic_train_10k.jsonl', lines=True)
    synval = pd.read_json(ROOT/'protocol/synthetic_validation.jsonl', lines=True)
    assert len(synthetic) == 10000 and synthetic.image_id.is_unique
    assert len(synval) == 1858 and set(synthetic.image_id).isdisjoint(synval.image_id)
    frame, raw = real.load_protocol()
    rows = frame[frame.split == 'test'].reset_index(drop=True)
    assert len(rows) == 500 and rows.image_id.is_unique
    canonical = pd.read_json(ROOT/'protocol/real_manifest.jsonl', lines=True)
    assert rows.image_id.tolist() == canonical.loc[canonical.split == 'test', 'image_id'].tolist()
    checkpoint_sha = sha(CHECKPOINT)
    saved = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    assert saved['config_sha256'] == sha(ROOT/'config.json')
    assert saved['category_order'] == real.CLASSES
    completed = json.loads((ROOT/'real_adaptation/COMPLETE.json').read_text())
    assert completed['initialization_sha256'] == checkpoint_sha, 'Stage 2 did not start from this checkpoint'
    for path in [ROOT/'final_test/binary_selected_predictions.jsonl',
                 real.ROOT/'final_test/finetuned_last_two_binary_predictions.jsonl']:
        previous = pd.read_json(path, lines=True)
        assert previous.image_id.tolist() == rows.image_id.tolist()
    identity = dict(checkpoint_sha256=checkpoint_sha, config_sha256=sha(ROOT/'config.json'),
                    real_split_sha256=config['real_split_sha256'], synthetic_manifest_sha256=seq.EXPECTED,
                    test_ids_sha256=hashlib.sha256(json.dumps(rows.image_id.tolist()).encode()).hexdigest())
    DEST.mkdir(exist_ok=True)
    if (DEST/'COMPLETE.json').exists():
        old = json.loads((DEST/'COMPLETE.json').read_text())
        assert old['identity'] == identity
        print('REUSING_COMPLETE_EVALUATION', flush=True)
    else:
        started = time.time()
        base = real.base_model().cuda().eval().requires_grad_(False)
        # Tail references only the last two modules; prefix is never overwritten.
        tail = real.Tail(base).cuda().eval().requires_grad_(False)
        tail.load_state_dict(saved['model_state_dict'], strict=True)
        processor = AutoImageProcessor.from_pretrained(real.MODEL_ID, revision=real.REVISION, local_files_only=True)
        predictions = []
        with torch.inference_mode():
            for start in range(0, len(rows), 8):
                images = []
                for row in rows.iloc[start:start+8].itertuples():
                    rgba = raw[row.original_split][row.original_index]['image'].convert('RGBA')
                    images.append(Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB'))
                inputs = processor(images=images, return_tensors='pt').to('cuda')
                hidden = base.embeddings(inputs['pixel_values'])
                for block in base.encoder.layers[:-2]:
                    result = block(hidden, attention_mask=None)
                    hidden = result[0] if isinstance(result, tuple) else result
                # Preserve the original training-cache quantization.
                predictions.append(torch.sigmoid(tail(hidden.half().float())).cpu().numpy())
                if start % 80 == 0: print('TEST_PROGRESS', start, len(rows), flush=True)
        probabilities = np.concatenate(predictions)
        targets = real.targets(rows)
        assert probabilities.shape == targets.shape == (500,13)
        assert np.isfinite(probabilities).all()
        atomic('metrics.json', evaluate(targets, probabilities, real.CLASSES))
        tmp = DEST/'predictions.npz.part'
        with tmp.open('wb') as f:
            np.savez_compressed(f, image_ids=rows.image_id.to_numpy(dtype=str), targets=targets,
                probabilities=probabilities, categories=np.array(real.CLASSES), checkpoint_sha256=np.array(checkpoint_sha))
        tmp.replace(DEST/'predictions.npz')
        table = rows[['image_id','split','source','misleader','is_misleading']].copy()
        table['probability_misleading'] = probabilities[:,0]
        for k,c in enumerate(real.CLASSES): table['p_'+c] = probabilities[:,k+1]
        tmp = DEST/'predictions.jsonl.part'; table.to_json(tmp, orient='records', lines=True); tmp.replace(DEST/'predictions.jsonl')
        atomic('provenance.json', dict(identity=identity, checkpoint_epoch=saved['epoch'],
            checkpoint_selection='best binary macro-F1 on synthetic validation only',
            synthetic_training_images=10000, synthetic_validation_images=1858,
            real_training_images=0, real_validation_used_for_selection=False, test_images=500,
            threshold=0.5, preprocessing=config['preprocessing'], prefix_quantization='float16 then float32',
            source_sha256=sha(__file__), evaluated_at_unix=time.time(), seconds=time.time()-started,
            caveats=['Evaluation added after other experiments; this test is a fixed held-out comparison set, not globally untouched.',
                     'No checkpoint or threshold was selected on these test results.',
                     'Real-only B uses category weights; B versus C is not a pure initialization ablation.']))
        atomic('COMPLETE.json', dict(identity=identity, checkpoint_epoch=saved['epoch'], test_images=500,
            test_used_for_tuning=False, no_training_performed=True, files={p.name:sha(p) for p in DEST.iterdir() if p.is_file()}))
    shutil.copy2(__file__, DEST/Path(__file__).name)
    comparison = []
    for name,p in [('A: synthetic-only 10k', DEST/'metrics.json'),
                   ('B: real-only',real.ROOT/'final_test/finetuned_last_two_binary_metrics.json'),
                   ('C: synthetic 10k then real', ROOT/'final_test/binary_selected_metrics.json')]:
        m=json.loads(p.read_text()); b=m['binary'];c=m['categories_on_true_misleading'];w=m['whole_pipeline']
        comparison.append(dict(experiment=name,test_images=500,binary_accuracy=b['accuracy'],
            binary_macro_f1=b['macro_f1'],binary_roc_auc=b['roc_auc'],category_macro_f1=c['macro_f1_all_12'],
            category_micro_f1=c['micro_f1'],hit_at_1=c['hit_at_1'],
            hit_at_2_any_exactly_two=c['hit_at_2_any_on_exactly_two_labels'],
            both_correct_at_2_exactly_two=c['both_correct_at_2_on_exactly_two_labels'],
            pipeline_category_macro_f1=w['macro_f1_all_12'],pipeline_hit_at_1=w['hit_at_1']))
    pd.DataFrame(comparison).to_csv(DEST/'comparison.csv', index=False)
    atomic('comparison.json',comparison)
    print(json.dumps(comparison, indent=2),flush=True)
    # Cloud verification uses SHA256 after round-trip; no Drive-dependent wait.
    for p in sorted(DEST.iterdir()):
        if not p.is_file():continue
        target=BUCKET+'/'+p.name
        subprocess.run(['gcloud','storage','cp',str(p),target],check=True)
        check=DEST/(p.name+'.cloudcheck')
        try:
            subprocess.run(['gcloud','storage','cp',target,str(check)],check=True)
            assert sha(check)==sha(p)
        finally:
            check.unlink(missing_ok=True)
        print('CLOUD_VERIFIED',p.name,flush=True)
    print('SYNTHETIC_ONLY_COMMON_TEST_COMPLETE',flush=True)

if __name__ == '__main__': main()
