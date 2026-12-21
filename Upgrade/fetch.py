from pathlib import Path
import tempfile, requests,re,sys,os,concurrent.futures,zipfile,shutil,time
cache=Path(os.environ.get('ARRAY_CACHE',Path(tempfile.gettempdir())/'ArrayPAD26'))
cache.mkdir(exist_ok=True,parents=True)
ids={'MT':'18UlvYDL6UGZ2rs0yaDsSzoUlw8KI5ABY','SPIGA':'1h0qA5ysKorpeDNRXe9oYkVcVe8UYyzP7'}
def drive(key):
    i=ids[key]
    url='https://drive.google.com/uc?export=download&id='+i
    r=requests.get(url,stream=True,timeout=35)
    r.raise_for_status()
    if 'text/html' in r.headers.get('Content-Type',''):
        html=r.text
        print(key,re.sub('<.*?>',' ',html.split('<body>')[-1])[:250],flush=True)
        val=re.search(r'name="uuid" value="([^"]+)"',html)
        if not val:raise ValueError('no download confirmation')
        url='https://drive.usercontent.google.com/download?id='+i+'&export=download&confirm=t&uuid='+val[1]
    return url
