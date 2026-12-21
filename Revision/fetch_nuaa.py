import os,tempfile,requests,hashlib
from pathlib import Path
base=Path(os.environ.get('ARRAY_CACHE',Path(tempfile.gettempdir())/'ArrayPAD26'))
path=base/'nuaa.zip'
digest='14b3427be17582abfb5131c178428d5fe5e9a7617e18967a7fa76abead2b3522'
def fetch():
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==digest:
        print('Verified NUAA archive',path.stat().st_size,'bytes',flush=True);return
    tmp=path.with_suffix('.partial')
    with requests.get('https://www.kaggle.com/api/v1/datasets/download/immada/cropped-and-align-nuaa',stream=True,timeout=90) as r,tmp.open('wb') as out:
        r.raise_for_status()
        for chunk in r.iter_content(1024*1024):
            if chunk:out.write(chunk)
    assert hashlib.sha256(tmp.read_bytes()).hexdigest()==digest
    tmp.replace(path)
    print('Verified NUAA archive',path.stat().st_size,'bytes',flush=True)
if __name__=='__main__':fetch()
