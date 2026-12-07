"""Cleanup-safe compatibility adapter for the recorded B/C implementations.
Supplies only shared synthetic validation and verified Cloud backup; no retired run.
"""
from pathlib import Path
import os,subprocess,tempfile,hashlib
import pandas as pd
PROTOCOL=Path(__file__).resolve().parents[1]/"protocol"
def partitions():
    frame=pd.read_json(PROTOCOL/"synthetic_validation.jsonl",lines=True)
    assert len(frame)==1858 and frame.image_id.is_unique
    return {"synthetic_validation":frame}
def copy_to_drive(path,relative=None):
    # Historical name retained for import compatibility. This adapter uses GCS,
    # not the retired shared-client Drive transport; it never deletes remote files.
    uri=os.environ.get("SIGLIP_BACKUP_URI","")
    if not uri.startswith("gs://"):
        raise RuntimeError("Set SIGLIP_BACKUP_URI to the approved private gs:// folder before reproduction")
    path=Path(path); target=uri.rstrip("/")+"/"+(relative or path.name)
    subprocess.run(["gcloud","storage","cp",str(path),target],check=True)
    with tempfile.TemporaryDirectory() as d:
        restored=Path(d)/path.name
        subprocess.run(["gcloud","storage","cp",target,str(restored)],check=True)
        digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        assert digest(restored)==digest(path),"Cloud backup verification failed"
