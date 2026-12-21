"""Reproduction downloads into a dedicated data cache. Source images are not packaged."""
from pathlib import Path
import requests,subprocess,json,os,time
from fetch import cache,drive
from prepare import work,filehash
expected=['9f349da30bb755c3af41929270d6c5560121dd09121616980f05cb4e7b00b988',
          '5e6f2800d1ba6653072340daea433a9eb09b1c25d6a60d16158396e45f9f67ee']
rev='2d738f56e0e7f925ea36ae7c808ea925264aacec'
def stream(url,path):
    if path.exists():return
    tmp=path.with_suffix(path.suffix+'.partial')
    for attempt in range(5):
        try:
            start=tmp.stat().st_size if tmp.exists() else 0
            headers={'Range':f'bytes={start}-'} if start else {}
            with requests.get(url,headers=headers,timeout=180,stream=True) as res:
                res.raise_for_status()
                if 'text/html' in res.headers.get('Content-Type',''):raise ValueError('Expected a binary file')
                if res.status_code==206:
                    assert res.headers['Content-Range'].startswith(f'bytes {start}-')
                with tmp.open('ab' if res.status_code==206 else 'wb') as f:
                    for chunk in res.iter_content(1048576):f.write(chunk)
            tmp.replace(path)
            return
        except requests.RequestException:
            if attempt==4:raise
            time.sleep(5+attempt*3)
def validate():
    result=[]
    for i in range(2):
        f=cache/f'full{i}.parquet'
        digest=filehash(f)
        assert digest==expected[i],f
        result.append(dict(source=f'CelebA shard {i}',bytes=f.stat().st_size,sha256=digest))
    f=cache/'MT.zip'
    assert f.stat().st_size==657346652 and (cache/'MTverified').exists()
    digest=filehash(f)
    manifest=Path(__file__).with_name('sources.json')
    if manifest.exists():
        assert json.loads(manifest.read_text())[-1]['sha256']==digest
    result.append(dict(source='MT (RAR5)',bytes=f.stat().st_size,sha256=digest))
    manifest.write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':
    work.mkdir(exist_ok=True)
    stream('https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth',work/'mobilenet_v2-7ebf99e0.pth')
    for i in range(2):
        url=f'https://huggingface.co/datasets/flwrlabs/celeba/resolve/{rev}/img_align%2Bidentity%2Battr/train-{i:05}-of-00019.parquet'
        stream(url,cache/f'full{i}.parquet')
    if not (cache/'MT.zip').exists():stream(drive('MT'),cache/'MT.zip')
    subprocess.run([os.getenv('ARRAY_7Z',r'C:\Program Files\7-Zip\7z.exe'),'t','-tRar5',str(cache/'MT.zip')],check=True)
    (cache/'MTverified').touch()
    validate()
    if not (work/'spiga_wflw.pt').exists():stream(drive('SPIGA'),work/'spiga_wflw.pt')
