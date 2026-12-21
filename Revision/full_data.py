"""Use the four public annotation tables specified in torchvision's CelebA loader."""
import requests,os,tempfile,pathlib,hashlib,concurrent.futures,re
base=pathlib.Path(os.environ.get('ARRAY_CACHE',pathlib.Path(tempfile.gettempdir())/'ArrayPAD26'))/'official'
base.mkdir(exist_ok=True,parents=True)
files=[("0B7EVK8r0v71pblRyaVFSWGxPY0U","75e246fa4810816ffd6ee81facbd244c","list_attr_celeba.txt"),
("1_ee_0u7vcNLOfNLegJRHmolfH5ICW-XS","32bd1bd63d3c78cd57e08160ec5ed1e2","identity_CelebA.txt"),
("0B7EVK8r0v71pd0FJY3Blby1HUTQ","cc24ecafdb5b50baae59b03474781f8c","list_landmarks_align_celeba.txt"),
("0B7EVK8r0v71pY0NSMzRuSXJEVkk","d32c9cbf5e040fd4025c592c306e6668","list_eval_partition.txt")]
def get(item):
    key,digest,name=item
    dest=base/name
    if dest.exists() and hashlib.md5(dest.read_bytes()).hexdigest()==digest:return
    for link in ['https://drive.google.com/uc?export=download&id='+key,'https://drive.usercontent.google.com/download?id='+key+'&export=download&confirm=t']:
        try:
            r=requests.get(link,timeout=80)
            print(name,r.status_code,len(r.content),hashlib.md5(r.content).hexdigest(),flush=True)
            if hashlib.md5(r.content).hexdigest()==digest:
                dest.write_bytes(r.content);return
        except Exception as e:print(str(e)[:95])
    raise ValueError(name)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(get,files))
