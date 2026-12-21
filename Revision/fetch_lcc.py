import os,tempfile,requests,zipfile,hashlib
from pathlib import Path
cache=Path(os.environ.get('ARRAY_CACHE',Path(tempfile.gettempdir())/'ArrayPAD26'))
cache.mkdir(exist_ok=True,parents=True)
archive=cache/'lcc.zip'
def fetch():
    if not archive.exists():
        tmp=archive.with_suffix('.part')
        with requests.get('https://www.kaggle.com/api/v1/datasets/download/aleksandrpikul222/lcc-fasd',stream=True,timeout=100) as r,tmp.open('wb') as out:
            r.raise_for_status()
            for j,chunk in enumerate(r.iter_content(2**20)):
                out.write(chunk)
                if j%500==0:print(j,'MiB',flush=True)
        with zipfile.ZipFile(tmp) as z:print(len(z.namelist()))
        tmp.replace(archive)
    with archive.open('rb') as f:print(hashlib.file_digest(f,'sha256').hexdigest())
    with zipfile.ZipFile(archive) as z:print(z.namelist()[::max(1,len(z.namelist())//6)])
if __name__=='__main__':fetch()
