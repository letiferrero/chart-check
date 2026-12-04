from pathlib import Path
import sys,json,time,numpy as np,torch
from datasets import load_dataset,load_from_disk
from huggingface_hub import HfApi
from transformers import AutoImageProcessor,SiglipVisionModel
from run import RAW,OUT,OLD,resolve_revision,atomic_json,copy_to_drive,seeds,partitions
from prepare import raw_images
seeds(); OUT.mkdir(exist_ok=True)
revision=resolve_revision()
provenance={'resolved_model_revision':revision,'historical_model_revision':None,
            'resolution_method':'Resolved from the recovery model cache; the historical extraction did not record a commit hash.'}
atomic_json(OUT/'base_revision.json',provenance)
print('Resolved base model revision:',revision,flush=True)
destination=RAW/'real/hf_dataset'
if not (destination/'dataset_dict.json').exists():
 dataset_revision=HfApi().dataset_info('UKPLab/misviz').sha
 real=load_dataset('UKPLab/misviz',revision=dataset_revision)
 assert {k:len(v) for k,v in real.items()}=={'train':131,'validation':396,'test':2077}
 temporary=destination.with_name('hf_dataset.part'); temporary.parent.mkdir(parents=True,exist_ok=True)
 real.save_to_disk(str(temporary))
 atomic_json(temporary/'source_revision.json',{'dataset':'UKPLab/misviz','revision':dataset_revision})
 temporary.replace(destination)
 print('Official real dataset downloaded with its revision recorded. Test images were not decoded.',flush=True)
real=load_from_disk(str(destination)); frame=partitions()['real_validation'].iloc[:8]
config=json.loads((OLD/'features/synthetic_train/extraction_config.json').read_text())
model=SiglipVisionModel.from_pretrained(config['model_id'],revision=revision,attn_implementation='eager').cuda().eval()
model.requires_grad_(False)
processor=AutoImageProcessor.from_pretrained(config['model_id'],revision=revision)
inputs=processor(images=list(raw_images(frame,real)),return_tensors='pt').to('cuda')
with torch.inference_mode(): features=model(**inputs).pooler_output.float().cpu().numpy()
with np.load(OLD/'features/real_validation/embeddings.npz',allow_pickle=False) as saved: original=saved['features'][:8]
assert np.allclose(features,original,atol=.02,rtol=.02)
provenance.update({'validation_consistency_max_absolute_error':float(np.abs(features-original).max()),
                   'validation_samples_checked':8,'original_extraction_config_unchanged':True})
atomic_json(OUT/'base_revision.json',provenance); copy_to_drive(OUT/'base_revision.json')
copy_to_drive(destination/'source_revision.json','protocol/real_dataset_revision.json')
print('Original validation feature consistency verified:',provenance,flush=True)
