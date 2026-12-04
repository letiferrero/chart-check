"""Evaluate both selected models on the identical real test set, only after training."""
import copy, json, time, hashlib
import numpy as np
import torch
from torch import nn
from datasets import load_from_disk
from transformers import AutoImageProcessor, SiglipVisionModel
from run import OLD, RAW, OUT, CODE, CLASSES, partitions, labels, PartialSiglip, atomic_json, copy_to_drive, seeds, resolve_revision
from prepare import raw_images
from metrics import evaluate


def main():
    seeds()
    for mode in ['frozen','finetuned']:
        assert (OUT/mode/'COMPLETE.json').exists(), 'Both training runs must be complete before test evaluation.'
    signature = {mode:hashlib.sha256((OUT/mode/'best.pt').read_bytes()).hexdigest() for mode in ['frozen','finetuned']}
    destination=OUT/'final_test'; destination.mkdir(exist_ok=True)
    if (destination/'COMPLETE.json').exists():
        assert json.loads((destination/'COMPLETE.json').read_text())['checkpoint_hashes']==signature
        print('Final test already evaluated for these frozen checkpoints. Reusing saved results.',flush=True)
        return
    frame=partitions()['real_test']; y=labels(frame)
    config=json.loads((OLD/'features/synthetic_train/extraction_config.json').read_text())
    revision=resolve_revision()
    encoder=SiglipVisionModel.from_pretrained(config['model_id'],revision=revision,attn_implementation='eager').cuda().eval()
    encoder.requires_grad_(False)
    processor=AutoImageProcessor.from_pretrained(config['model_id'],revision=revision)
    frozen=nn.Linear(768,13).cuda().eval()
    frozen.load_state_dict(torch.load(OUT/'frozen/best.pt',map_location='cpu',weights_only=False)['model_state_dict'])
    # Independent modules prevent fine-tuned weights from overwriting the frozen encoder.
    fine=PartialSiglip(copy.deepcopy(encoder),nn.Linear(768,13)).cuda().eval()
    fine.load_state_dict(torch.load(OUT/'finetuned/best.pt',map_location='cpu',weights_only=False)['model_state_dict'])
    real=load_from_disk(str(RAW/'real/hf_dataset'))
    outputs={'frozen':[],'finetuned':[]}
    with torch.inference_mode():
        for start in range(0,len(frame),8):
            rows=frame.iloc[start:start+8]
            inputs=processor(images=list(raw_images(rows,real)),return_tensors='pt').to('cuda')
            hidden=encoder.embeddings(inputs['pixel_values'])
            for layer in encoder.encoder.layers[:-1]:
                result=layer(hidden,attention_mask=None)
                hidden=result[0] if isinstance(result,tuple) else result
            result=encoder.encoder.layers[-1](hidden,attention_mask=None)
            last=result[0] if isinstance(result,tuple) else result
            pooled=encoder.head(encoder.post_layernorm(last))
            outputs['frozen'].append(torch.sigmoid(frozen(pooled)).cpu().numpy())
            outputs['finetuned'].append(torch.sigmoid(fine(hidden.half().float())).cpu().numpy())
            if start % 256 == 0: print('Final real test:',start,'/',len(frame),flush=True)
    comparison={}
    for mode,chunks in outputs.items():
        probabilities=np.concatenate(chunks); assert probabilities.shape==(2077,13)
        report=evaluate(y,probabilities,CLASSES)
        comparison[mode]={'binary_macro_f1':report['binary']['macro_f1'],
                          'binary_accuracy':report['binary']['accuracy'],
                          'category_macro_f1':report['categories_on_true_misleading']['macro_f1_all_12'],
                          'category_hit_at_1':report['categories_on_true_misleading']['hit_at_1']}
        atomic_json(destination/f'{mode}_metrics.json',report); copy_to_drive(destination/f'{mode}_metrics.json')
        table=frame.copy(); table['probability_misleading']=probabilities[:,0]
        for k,category in enumerate(CLASSES): table['p_'+category]=probabilities[:,k+1]
        table.to_json(destination/f'{mode}_predictions.jsonl',orient='records',lines=True)
        copy_to_drive(destination/f'{mode}_predictions.jsonl')
    atomic_json(destination/'comparison.json',comparison); copy_to_drive(destination/'comparison.json')
    atomic_json(destination/'COMPLETE.json',{'checkpoint_hashes':signature,'test_images':2077,
                'protocol_sha256':hashlib.sha256((CODE/'team_manifest.jsonl').read_bytes()).hexdigest(),
                'test_used_for_tuning':False,'completed_at_unix':time.time()})
    copy_to_drive(destination/'COMPLETE.json')
    print(json.dumps(comparison,indent=2),flush=True)
    print('BOTH MODELS TRAINED AND FINAL TEST ARTIFACTS VERIFIED ON SHARED DRIVE.',flush=True)


if __name__=='__main__':
    main()
    from report import main as generate_report
    generate_report()
