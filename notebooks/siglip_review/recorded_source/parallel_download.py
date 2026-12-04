"""Download the official archive in verified HTTP ranges; retain resumable chunks."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.request import Request,urlopen
import hashlib,json,time,shutil
ROOT=Path('/home/jupyter/siglip_data/raw_data/archives/synthetic')
ROOT.mkdir(parents=True,exist_ok=True)
SOURCES=json.loads(Path('/home/jupyter/siglip_training/data_sources.json').read_text())['synthetic_parts']
CHUNK=64*1024*1024
jobs=[]
for part in SOURCES:
 target=ROOT/part['name']
 if target.exists() and target.stat().st_size==part['bytes']:
  if hashlib.md5(target.read_bytes()).hexdigest()==part['md5']:
   print('Verified existing archive part:',target.name,flush=True); continue
 folder=ROOT/'range_chunks'/part['name']; folder.mkdir(parents=True,exist_ok=True)
 for start in range(0,part['bytes'],CHUNK):
  end=min(start+CHUNK,part['bytes'])-1
  jobs.append((part,start,end,folder/f'{start:012d}.chunk'))
def fetch(job):
 part,start,end,path=job; expected=end-start+1
 if path.exists() and path.stat().st_size==expected: return expected
 for attempt in range(8):
  try:
   request=Request(part['url'],headers={'User-Agent':'ChartCheck-dataset-setup/1.0','Range':f'bytes={start}-{end}'})
   with urlopen(request,timeout=90) as response:
    assert response.status==206 and response.headers.get('Content-Range')==f'bytes {start}-{end}/{part["bytes"]}'
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
     shutil.copyfileobj(response,stream,1024*1024)
   assert temporary.stat().st_size==expected
   temporary.replace(path); return expected
  except Exception:
   if attempt==7: raise
   time.sleep(min(60 * 2**attempt, 600))
jobs.sort(key=lambda job: job[1])
done=0; total=sum(j[2]-j[1]+1 for j in jobs); started=time.monotonic()
with ThreadPoolExecutor(max_workers=2) as executor:
 for future in as_completed([executor.submit(fetch,j) for j in jobs]):
  done+=future.result(); elapsed=time.monotonic()-started
  print(f'Official data download: {done/2**30:.2f}/{total/2**30:.2f} GiB; {done/max(elapsed,1)/2**20:.1f} MiB/s',flush=True)
for part in SOURCES:
 target=ROOT/part['name']
 if target.exists() and target.stat().st_size==part['bytes']:
  continue
 temporary=target.with_suffix(target.suffix+'.range.part'); digest=hashlib.md5()
 with temporary.open('wb') as output:
  for start in range(0,part['bytes'],CHUNK):
   path=ROOT/'range_chunks'/part['name']/f'{start:012d}.chunk'
   with path.open('rb') as stream:
    for chunk in iter(lambda:stream.read(1024*1024),b''):
     output.write(chunk); digest.update(chunk)
 assert temporary.stat().st_size==part['bytes'] and digest.hexdigest()==part['md5'],part['name']
 temporary.replace(target)
 # These are generated download chunks, not source data; the verified archive is retained.
 for path in (ROOT/'range_chunks'/part['name']).glob('*.chunk'): path.unlink()
 print('Official MD5 verified:',target.name,flush=True)
print('All public archive parts downloaded and checksum-verified.',flush=True)
