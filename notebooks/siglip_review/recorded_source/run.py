"""Reproducible frozen and partial fine-tuning experiments for the shared team split."""
from pathlib import Path
import argparse, hashlib, json, os, random, subprocess, time, gc
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from metrics import evaluate

HOME = Path('/home/jupyter')
CODE = Path(__file__).resolve().parent
OLD = HOME / 'jupyter_artifacts/siglip-base-384'
OUT = HOME / 'siglip_runs_20261202'
CACHE = HOME / 'siglip_token_cache'
RAW = HOME / 'siglip_data/raw_data'
DRIVE_ID = '14_NFIpKnGkVGErZhXHb3Hky6PpEHx3TX'
RCLONE = HOME / '.local/siglip-tools/rclone'
SECRET = HOME / '.config/rclone/siglip-limited.conf'
CLASSES = ['3d', 'discretized continuous variable', 'dual axis', 'inappropriate axis range',
           'inappropriate item order', 'inappropriate use of line chart', 'inappropriate use of pie chart',
           'inconsistent binning size', 'inconsistent tick intervals', 'inverted axis',
           'misrepresentation', 'truncated axis']
SEED = 42


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def copy_to_drive(path, relative=None):
    """Copy without deletions and wait for checksum verification before continuing."""
    relative = relative or str(path.relative_to(OUT))
    base = [str(RCLONE), '--config', str(SECRET), '--drive-root-folder-id', DRIVE_ID,
            '--timeout', '90s', '--contimeout', '20s', '--retries', '3', '--low-level-retries', '3',
            '--log-level', 'ERROR', '--tpslimit', '2', '--checkers', '1', '--transfers', '1']
    digest = hashlib.md5()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    for attempt in range(12):
        try:
            subprocess.run(base + ['copyto', str(path), 'siglip_runs:' + relative], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            remote = subprocess.check_output(base + ['md5sum', 'siglip_runs:' + relative], text=True, stderr=subprocess.PIPE)
            assert remote.split()[0] == digest.hexdigest(), 'Drive checksum mismatch'
            return
        except (subprocess.CalledProcessError, AssertionError, IndexError):
            if attempt == 11:
                raise
            delay = min(15 * 2**attempt, 300)
            print(f'Drive backup verification pending for {relative}; training paused for {delay}s before retry {attempt+2}/12.', flush=True)
            time.sleep(delay)


def seeds():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False


def resolve_revision():
    historical = json.loads((OLD/'features/synthetic_train/extraction_config.json').read_text())
    if historical.get('model_revision'): return historical['model_revision']
    sidecar = OUT/'base_revision.json'
    if sidecar.exists(): return json.loads(sidecar.read_text())['resolved_model_revision']
    from huggingface_hub import try_to_load_from_cache
    cached = try_to_load_from_cache(historical['model_id'], 'model.safetensors')
    assert isinstance(cached, str), 'A resolved base-model revision is required.'
    revision = Path(cached).parent.name
    assert len(revision) == 40 and all(c in '0123456789abcdef' for c in revision)
    return revision


def protocol():
    frame = pd.read_json(CODE / 'team_manifest.jsonl', lines=True)
    expected = {('synthetic', 'train'): 46164, ('synthetic', 'validation'): 1858,
                ('real', 'validation'): 395, ('real', 'test'): 2077}
    assert frame.groupby(['source', 'split']).size().to_dict() == expected
    assert frame.image_id.is_unique
    assert 'real/validation/34' not in set(frame.image_id)
    assert set(c for labels in frame.misleader for c in labels) == set(CLASSES)
    return frame


def labels(frame):
    y = np.zeros((len(frame), 13), dtype=np.float32)
    for j, row in enumerate(frame.itertuples()):
        y[j, 0] = row.is_misleading
        for label in row.misleader:
            y[j, 1 + CLASSES.index(label)] = 1
    assert np.array_equal(y[:, 0], y[:, 1:].any(axis=1))
    return y


def partitions():
    frame = protocol()
    return {name: frame[(frame.source == source) & (frame.split == split)].reset_index(drop=True)
            for name, source, split in [('train', 'synthetic', 'train'), ('synthetic_validation', 'synthetic', 'validation'),
                                       ('real_validation', 'real', 'validation'), ('real_test', 'real', 'test')]}


def load_old_features(frame, name):
    root = OLD / 'features'
    if name == 'train':
        saved = pd.read_json(OLD / 'synthetic_train_manifest.jsonl', lines=True)
        assert saved.image_id.tolist() == frame.image_id.tolist()
        chunks = []
        for start in range(0, len(frame), 256):
            with np.load(root / 'synthetic_train' / f'block_{start:06d}.npz', allow_pickle=False) as block:
                assert block['image_ids'].tolist() == frame.image_id.iloc[start:start+256].tolist()
                assert np.array_equal(block['targets'], frame.is_misleading.iloc[start:start+256])
                chunks.append(block['features'])
        x = np.concatenate(chunks)
    elif name == 'real_validation':
        with np.load(root / 'real_validation/embeddings.npz', allow_pickle=False) as block:
            assert block['image_ids'].tolist() == frame.image_id.tolist()
            assert np.array_equal(block['targets'], frame.is_misleading)
            x = block['features']
    else:
        with np.load(CACHE / f'{name}_pooled.npz', allow_pickle=False) as block:
            assert block['image_ids'].tolist() == frame.image_id.tolist()
            x = block['features']
    assert x.shape == (len(frame), 768) and x.dtype == np.float32 and np.isfinite(x).all()
    return x


def loss_function(logits, targets, positive_weights):
    binary = nn.functional.binary_cross_entropy_with_logits(logits[:, 0], targets[:, 0])
    positive = targets[:, 0] == 1
    category = (nn.functional.binary_cross_entropy_with_logits(logits[positive, 1:], targets[positive, 1:],
                pos_weight=positive_weights) if positive.any() else logits[:, 1:].sum() * 0)
    return binary + category


def weights(y):
    positive_rows = y[y[:, 0] == 1, 1:]
    count = positive_rows.sum(axis=0)
    assert (count > 0).all()
    # Training-only weights soften the imbalance without an extreme rare-label penalty.
    return torch.tensor(np.sqrt((len(positive_rows)-count) / count).clip(1, 10), dtype=torch.float32, device='cuda')


def predict(model, loader):
    model.eval(); chunks = []
    with torch.inference_mode():
        for x, _ in loader:
            chunks.append(torch.sigmoid(model(x.cuda().float())).cpu().numpy())
    return np.concatenate(chunks)


class Tokens(Dataset):
    def __init__(self, frame, name):
        self.x = np.load(CACHE / f'{name}_tokens.npy', mmap_mode='r')
        meta = json.loads((CACHE / f'{name}_tokens.json').read_text())
        assert meta['image_ids'] == frame.image_id.tolist()
        assert self.x.shape == (len(frame), 576, 768)
        self.y = labels(frame)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.x[i], dtype=np.float32)), torch.from_numpy(self.y[i])


class PartialSiglip(nn.Module):
    """Train the last transformer block, final normalization, pooling and both heads."""
    def __init__(self, encoder, heads):
        super().__init__()
        self.last_block = encoder.encoder.layers[-1]
        self.post_layernorm = encoder.post_layernorm
        self.pooler = encoder.head
        self.heads = heads
        self.requires_grad_(True)
    def forward(self, tokens):
        output = self.last_block(tokens, attention_mask=None)
        hidden = output[0] if isinstance(output, tuple) else output
        return self.heads(self.pooler(self.post_layernorm(hidden)))


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.pt.part')
    torch.save(payload, temporary)
    temporary.replace(path)
    copy_to_drive(path)


def _fit(mode):
    seeds(); frames = partitions(); OUT.mkdir(exist_ok=True)
    directory = OUT / mode; directory.mkdir(exist_ok=True)
    assert not (directory / 'COMPLETE.json').exists(), 'Completed run already exists; do not overwrite.'
    if mode == 'frozen':
        datasets = {}
        for name, frame in frames.items():
            if name == 'real_test': continue
            if name == 'synthetic_validation' and not (CACHE / f'{name}_pooled.npz').exists(): continue
            datasets[name] = TensorDataset(torch.from_numpy(load_old_features(frame, name)), torch.from_numpy(labels(frame)))
        model = nn.Linear(768, 13).cuda()
        config = {'mode': mode, 'batch_size': 256, 'gradient_accumulation': 1,
                  'learning_rate_heads': 1e-3, 'max_epochs': 50}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    else:
        from transformers import SiglipVisionModel
        old_config = json.loads((OLD / 'features/synthetic_train/extraction_config.json').read_text())
        encoder = SiglipVisionModel.from_pretrained(old_config['model_id'], revision=resolve_revision(), attn_implementation='eager').cuda()
        heads = nn.Linear(768, 13).cuda()
        frozen = torch.load(OUT / 'frozen/best.pt', map_location='cpu', weights_only=False)
        heads.load_state_dict(frozen['model_state_dict'])
        model = PartialSiglip(encoder, heads).cuda()
        del encoder; gc.collect(); torch.cuda.empty_cache()
        datasets = {name: Tokens(frame, name) for name, frame in frames.items() if name != 'real_test'}
        config = {'mode': mode, 'batch_size': 16, 'gradient_accumulation': 2,
                  'learning_rate_heads': 1e-4, 'learning_rate_encoder': 1e-5, 'max_epochs': 50,
                  'trainable_encoder_blocks': [11], 'frozen_prefix_blocks': list(range(11)),
                  'token_cache_storage_dtype': 'float16', 'compute_dtype': 'float32',
                  'checkpoint_format': 'last-block-pooler-and-heads; base weights identified by revision'}
        encoder_parameters = [p for name, p in model.named_parameters() if not name.startswith('heads.')]
        optimizer = torch.optim.AdamW([{'params': encoder_parameters, 'lr': 1e-5},
                                      {'params': model.heads.parameters(), 'lr': 1e-4}], weight_decay=1e-4)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(datasets['train'], batch_size=config['batch_size'], shuffle=True, generator=generator, num_workers=0)
    validation_loaders = {name: DataLoader(dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)
                          for name, dataset in datasets.items() if name != 'train'}
    y = labels(frames['train']); positive_weights = weights(y)
    config.update({'seed': SEED, 'patience': 20, 'weight_decay': 1e-4,
                   'selection_metric': 'real_validation.binary.macro_f1', 'thresholds': 0.5,
                   'category_loss': 'BCE on true misleading training images only',
                   'category_positive_weights': positive_weights.cpu().tolist(), 'category_order': CLASSES,
                   'protocol_sha256': hashlib.sha256((CODE / 'team_manifest.jsonl').read_bytes()).hexdigest(),
                   'base_extraction_config': json.loads((OLD / 'features/synthetic_train/extraction_config.json').read_text()),
                   'resolved_base_revision': resolve_revision(),
                   'torch_version': torch.__version__, 'cudnn_enabled': False,
                   'started_at_unix': time.time(), 'test_used_for_selection': False,
                   'validation_domains_during_training': list(validation_loaders),
                   'synthetic_validation_is_diagnostic_not_selection': True})
    atomic_json(directory / 'config.json', config); copy_to_drive(directory / 'config.json')
    copy_to_drive(CODE / 'team_manifest.jsonl', 'protocol/team_manifest.jsonl')
    history = []; best = -1.; best_category = -1.; stale = 0; start_epoch = 1
    if (directory / 'last.pt').exists():
        previous = torch.load(directory / 'last.pt', map_location='cpu', weights_only=False)
        assert previous['config']['protocol_sha256'] == config['protocol_sha256']
        model.load_state_dict(previous['model_state_dict']); optimizer.load_state_dict(previous['optimizer_state_dict'])
        history = previous['history']; best = previous['best_score']; best_category = previous['best_category_score']; stale = previous['stale']
        start_epoch = previous['epoch'] + 1
        random.setstate(previous['python_rng']); np.random.set_state(previous['numpy_rng'])
        torch.set_rng_state(previous['torch_rng']); torch.cuda.set_rng_state_all(previous['cuda_rng'])
        generator.set_state(previous['loader_rng'])
    for epoch in range(start_epoch, config['max_epochs']+1):
        if stale >= config['patience']: break
        model.train(); total_loss = 0.; count = 0; start = time.perf_counter(); optimizer.zero_grad(set_to_none=True)
        for step, (x, target) in enumerate(train_loader):
            logits = model(x.cuda().float()); target = target.cuda()
            loss = loss_function(logits, target, positive_weights)
            assert torch.isfinite(loss)
            # Normalize each accumulation window, including a final incomplete window.
            window_start = step // config['gradient_accumulation'] * config['gradient_accumulation']
            window_size = min(config['gradient_accumulation'], len(train_loader)-window_start)
            (loss / window_size).backward()
            if (step+1) % config['gradient_accumulation'] == 0 or step+1 == len(train_loader):
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item() * len(target); count += len(target)
            if mode != 'frozen' and (step+1) % 500 == 0:
                print(f'{mode} epoch {epoch} batch {step+1}/{len(train_loader)}', flush=True)
        reports = {name: evaluate(labels(frames[name]), predict(model, loader), CLASSES)
                   for name, loader in validation_loaders.items()}
        score = reports['real_validation']['binary']['macro_f1']
        category_score = reports['real_validation']['categories_on_true_misleading']['macro_f1_all_12']
        improved = score > best
        category_improved = category_score > best_category
        best = max(best, score); best_category = max(best_category, category_score)
        stale = 0 if improved else stale+1
        history.append({'epoch':epoch, 'train_loss':total_loss/count, 'real_binary_macro_f1':score,
                        'real_category_macro_f1':category_score,
                        'synthetic_binary_macro_f1':reports.get('synthetic_validation',{}).get('binary',{}).get('macro_f1'),
                        'elapsed_seconds':time.perf_counter()-start})
        # Epoch snapshots contain all trainable weights. The latest resume checkpoint also contains optimizer and RNG states.
        basic = {'epoch':epoch, 'model_state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                 'config':config, 'validation':reports}
        save_checkpoint(directory / f'epoch_{epoch:03d}.pt', basic)
        if improved: save_checkpoint(directory / 'best.pt', basic)
        if category_improved: save_checkpoint(directory / 'best_categories.pt', basic)
        resume = dict(basic, optimizer_state_dict=optimizer.state_dict(), history=history,
                      best_score=best, best_category_score=best_category, stale=stale,
                      python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state_all(), loader_rng=generator.get_state())
        save_checkpoint(directory / 'last.pt', resume)
        atomic_json(directory / 'history.json', history); copy_to_drive(directory / 'history.json')
        print(f'{mode} epoch={epoch} loss={total_loss/count:.4f} real binary macro-F1={score:.4f} real category macro-F1={category_score:.4f} stale={stale}/20 minutes={(time.perf_counter()-start)/60:.2f}', flush=True)
    best_checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(best_checkpoint['model_state_dict'])
    for name, loader in validation_loaders.items():
        probabilities = predict(model, loader)
        atomic_json(directory / f'{name}_metrics.json', evaluate(labels(frames[name]), probabilities, CLASSES))
        copy_to_drive(directory / f'{name}_metrics.json')
        table = frames[name][['image_id','source','split','is_misleading','misleader']].copy()
        table['probability_misleading'] = probabilities[:,0]
        for k, category in enumerate(CLASSES): table['p_'+category] = probabilities[:,k+1]
        table.to_json(directory / f'{name}_predictions.jsonl', orient='records', lines=True)
        copy_to_drive(directory / f'{name}_predictions.jsonl')
    atomic_json(directory / 'COMPLETE.json', {'best_epoch':best_checkpoint['epoch'], 'best_real_binary_macro_f1':best,
                'epochs_completed':len(history), 'test_evaluated':False, 'completed_at_unix':time.time()})
    copy_to_drive(directory / 'COMPLETE.json')
    print(mode, 'TRAINING COMPLETE; all artifacts verified on shared Drive.', flush=True)


def fit(mode):
    import fcntl
    directory = OUT / mode; directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.training.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (directory / 'COMPLETE.json').exists():
            print(mode, 'is already complete; reusing the saved run.', flush=True)
            return
        _fit(mode)


def finalize_frozen_synthetic():
    """Add the diagnostic domain without changing real-validation checkpoint selection."""
    directory=OUT/'frozen'
    assert (directory/'COMPLETE.json').exists()
    if (directory/'SYNTHETIC_DIAGNOSTIC_COMPLETE.json').exists(): return
    frame=partitions()['synthetic_validation']; x=load_old_features(frame,'synthetic_validation'); y=labels(frame)
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=256,shuffle=False)
    model=nn.Linear(768,13).cuda()
    by_epoch={}
    for path in sorted(directory.glob('epoch_*.pt')):
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        by_epoch[str(checkpoint['epoch'])]=evaluate(y,predict(model,loader),CLASSES)
    atomic_json(directory/'synthetic_validation_by_epoch.json',by_epoch)
    copy_to_drive(directory/'synthetic_validation_by_epoch.json')
    checkpoint=torch.load(directory/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict']); probabilities=predict(model,loader)
    atomic_json(directory/'synthetic_validation_metrics.json',evaluate(y,probabilities,CLASSES))
    copy_to_drive(directory/'synthetic_validation_metrics.json')
    table=frame.copy(); table['probability_misleading']=probabilities[:,0]
    for k,category in enumerate(CLASSES): table['p_'+category]=probabilities[:,k+1]
    table.to_json(directory/'synthetic_validation_predictions.jsonl',orient='records',lines=True)
    copy_to_drive(directory/'synthetic_validation_predictions.jsonl')
    atomic_json(directory/'SYNTHETIC_DIAGNOSTIC_COMPLETE.json',{'selection_checkpoint_unchanged':True,'best_epoch':checkpoint['epoch']})
    copy_to_drive(directory/'SYNTHETIC_DIAGNOSTIC_COMPLETE.json')
    print('Frozen synthetic validation diagnostic complete; selected checkpoint unchanged.',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('mode', choices=['frozen','finetuned']); args=parser.parse_args()
    fit(args.mode)
