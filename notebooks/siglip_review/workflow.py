"""Read/recover the three final Base experiments; expensive actions are explicit."""
from pathlib import Path
import json,hashlib,sys,os,shutil
import numpy as np
import pandas as pd
PACKAGE=Path(__file__).resolve().parent
MODEL_ID="google/siglip-base-patch16-384"
REVISION="41aec1c83b32e0a6fca20ad88ba058aa5b5ea394"
B="real_only_20261203"; C="sequential_10k_real_20261203"
CHECKPOINTS={"A":(C,"synthetic_adaptation"),"B":(B,"finetuned_last_two"),"C":(C,"real_adaptation")}
def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def verify_package():
    for name,value in read(PACKAGE/"SHA256SUMS.json").items():
        assert digest(PACKAGE/name)==value,name
    return True
def frames():
    real=pd.read_json(PACKAGE/"protocol/real_manifest.jsonl",lines=True)
    synthetic=pd.read_json(PACKAGE/"protocol/synthetic_train_10k.jsonl",lines=True)
    val=pd.read_json(PACKAGE/"protocol/synthetic_validation.jsonl",lines=True)
    assert real.groupby("split").size().to_dict()=={"train":1708,"validation":395,"test":500}
    assert real.image_id.is_unique and "real/validation/34" not in set(real.image_id)
    assert len(synthetic)==10000 and len(val)==1858
    assert set(synthetic.image_id).isdisjoint(val.image_id)
    return real,synthetic,val
def load_cache(kind,role,cache_root):
    real,syn,val=frames()
    rows=real[real.split==role].reset_index(drop=True) if kind=="real" else (syn if role=="train" else val)
    root=Path(cache_root);meta=read(root/(role+".json"))
    expected=read(PACKAGE/"results/runtime_metadata.json")[kind+"_cache_metadata"][role]
    assert meta["fingerprint"]==expected["fingerprint"]
    assert meta["image_ids"]==rows.image_id.tolist()
    tokens=np.load(root/(role+"_tokens.npy"),mmap_mode="r")
    pooled=np.load(root/(role+"_pooled.npy"),mmap_mode="r")
    assert tokens.shape==(len(rows),576,768) and tokens.dtype==np.float16
    assert pooled.shape==(len(rows),768) and pooled.dtype==np.float32
    return {"tokens":tokens,"pooled":pooled,"frame":rows}
def restore_model(tag,runs_root,device="cpu",allow_download=False):
    import torch
    from torch import nn
    from transformers import AutoImageProcessor,SiglipVisionModel
    if str(device).startswith("cuda") and torch.cuda.get_device_capability()[0]<7:torch.backends.cudnn.enabled=False
    run,stage=CHECKPOINTS[tag];path=Path(runs_root)/run/stage/"best_binary.pt"
    info=read(PACKAGE/"results/runtime_metadata.json")["checkpoint_parameters"][run+"/"+stage]
    assert digest(path)==info["sha256"],"Checkpoint identity differs"
    saved=torch.load(path,map_location="cpu",weights_only=False) # trusted hash-checked local artifact
    classes=read(PACKAGE/"protocol/labels.json")
    assert saved["category_order"]==classes
    base=SiglipVisionModel.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=not allow_download,attn_implementation="eager")
    class Tail(nn.Module):
        def __init__(self):
            super().__init__();self.blocks=nn.ModuleList(list(base.encoder.layers[-2:]));self.norm=base.post_layernorm;self.pooler=base.head
            self.heads=nn.Sequential(nn.Dropout(.1),nn.Linear(768,13))
        def forward(self,x):
            for block in self.blocks:
                out=block(x,attention_mask=None);x=out[0] if isinstance(out,tuple) else out
            return self.heads(self.pooler(self.norm(x)))
    tail=Tail();tail.load_state_dict(saved["model_state_dict"],strict=True)
    class ImageClassifier(nn.Module):
        def __init__(self):super().__init__();self.base=base;self.tail=tail
        def forward(self,pixel_values):
            x=self.base.embeddings(pixel_values)
            for block in self.base.encoder.layers[:-2]:
                out=block(x,attention_mask=None);x=out[0] if isinstance(out,tuple) else out
            return self.tail(x.half().float())
    model=ImageClassifier().to(device).eval().requires_grad_(False)
    processor=AutoImageProcessor.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=not allow_download)
    return model,processor

def recorded_modules():
    source=PACKAGE/"recorded_source"
    sys.path.insert(0,str(source))
    import real_only,sequential
    return real_only,sequential

def reproduce(action,job_root,real_dataset,cache_root,synthetic_workspace,allow_expensive=False):
    """New/resumed reproduction only; never modify the measured experiment folders.
    synthetic_workspace must contain siglip_data/raw_data/synthetic/png and metadata.
    """
    if not allow_expensive:raise RuntimeError("Explicit allow_expensive=True required")
    if not os.environ.get("SIGLIP_BACKUP_URI","").startswith("gs://"):
        raise RuntimeError("Configure the approved private Cloud backup URI first")
    real,seq=recorded_modules();job=Path(job_root)
    if job.name in [B,C] or job==Path("/home/jupyter/siglip_runs_20261202"):
        raise ValueError("Use a separate reproduction folder")
    protocol=job/"protocol";protocol.mkdir(parents=True,exist_ok=True)
    split=protocol/"team_real_split.csv";src=PACKAGE/"protocol/team_real_split.csv"
    if split.exists():assert digest(split)==digest(src)
    else:shutil.copy2(src,split)
    real.ROOT=job/"real_only";real.ROOT.mkdir(exist_ok=True)
    real_protocol=real.ROOT/"protocol";real_protocol.mkdir(exist_ok=True)
    actual_split=real_protocol/"team_real_split.csv"
    if actual_split.exists():assert digest(actual_split)==digest(split)
    else:shutil.copy2(split,actual_split)
    real.SPLIT_FILE=actual_split;real.REAL=Path(real_dataset);real.CACHE=Path(cache_root)/"real"
    seq.ROOT=job/"sequential";seq.CACHE=Path(cache_root)/"synthetic"
    seq.MANIFEST=PACKAGE/"protocol/synthetic_train_10k.jsonl";seq.PACKAGE=PACKAGE/"protocol"
    seq.HOME=Path(synthetic_workspace)
    # Keep training math unchanged; avoid redundant per-epoch weight archives.
    original=getattr(real,"_storage_original_checkpoint",real.checkpoint)
    real._storage_original_checkpoint=original
    real.checkpoint=lambda p,d:None if p.name.startswith("epoch_") else original(p,d)
    if action=="prepare":real.preflight();real.prepare();seq.prepare()
    elif action=="train_C":
        assert (seq.ROOT/"PREPARATION_COMPLETE.json").exists()
        synthetic,val,frame,_=seq.frames()
        for stage in seq.STAGES:seq.fit(stage,synthetic,val,frame)
        seq.atomic(seq.ROOT/"TRAINING_COMPLETE.json",dict(stages=seq.STAGES,config_sha256=seq.sha(seq.ROOT/"config.json")))
    elif action=="train_B":real.train()
    elif action=="evaluate_B_C":real.final_test();seq.final_test()
    else:raise ValueError(action)


def retrieve_saved_file(object_name,destination,allow_download=False):
    """Explicit retrieval from the verified private-Cloud inventory; no overwrites."""
    import subprocess,tempfile
    if not allow_download:raise RuntimeError("Explicit allow_download=True required")
    inventory=read(PACKAGE/"results/cloud_manifest.json")
    info=inventory[object_name];destination=Path(destination)
    if destination.exists():
        assert digest(destination)==info["sha256"],"Existing destination differs; choose another path"
        return destination
    destination.parent.mkdir(parents=True,exist_ok=True)
    temp=destination.with_name(destination.name+".part")
    subprocess.run(["gcloud","storage","cp","gs://valiant-pager-511409-p2-siglip-checkpoints/"+object_name,str(temp)],check=True)
    assert temp.stat().st_size==info["bytes"] and digest(temp)==info["sha256"]
    temp.replace(destination);return destination

def load_pooled_archive(path,kind,role,object_name):
    """Restore portable head-training embeddings with targets and exact ordered IDs."""
    inventory=read(PACKAGE/"results/cloud_manifest.json")
    assert digest(path)==inventory[object_name]["sha256"]
    real,syn,val=frames()
    rows=real[real.split==role].reset_index(drop=True) if kind=="real" else (syn if role=="train" else val)
    labels=read(PACKAGE/"protocol/labels.json")
    targets=np.array([[r.is_misleading]+[int(c in r.misleader) for c in labels] for r in rows.itertuples()],dtype=np.float32)
    with np.load(path,allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_ids"],rows.image_id.to_numpy(dtype=str))
        np.testing.assert_array_equal(saved["targets"],targets)
        features=saved["features"].copy()
    assert features.shape==(len(rows),768) and features.dtype==np.float32 and np.isfinite(features).all()
    return features,targets,rows
