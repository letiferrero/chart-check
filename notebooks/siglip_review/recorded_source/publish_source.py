from pathlib import Path
import subprocess
from run import CODE,OUT,copy_to_drive,atomic_json
for path in sorted(CODE.glob('*.py')):
    copy_to_drive(path,'source/'+path.name)
for name in ['README.md','data_sources.json','team_manifest.jsonl']:
    path=CODE/name
    if path.exists(): copy_to_drive(path,'source/'+name)
notebook=Path('/home/jupyter/03_siglip_frozen_and_finetuned.ipynb')
copy_to_drive(notebook,'notebooks/'+notebook.name)
freeze=subprocess.check_output(['/home/jupyter/venvs/siglip-p4/bin/python','-m','pip','freeze'],text=True)
p=OUT/'environment.txt';p.write_text(freeze);copy_to_drive(p)
copy_to_drive(OUT/'base_revision.json')
print('Current source, notebook, environment and revision backed up and verified.',flush=True)
