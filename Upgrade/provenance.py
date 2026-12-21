"""Compare every cached input reference and label with the complete verified sources."""
import hashlib,json
import numpy as np
from prepare import parts,mt_images,celeb,cache
import pyarrow.parquet as pq

def compare_inputs():
    def batches():
        for i in [0,1]:
            for j in range(pq.read_metadata(cache/f'full{i}.parquet').num_row_groups):
                yield parts/f'ca{i}_{j:03}.npz',celeb(i,j)
        stream=mt_images()
        import itertools
        for path in sorted(parts.glob('mt???.npz')):
            yield path,itertools.islice(stream,100)
        assert next(stream,None) is None
    n=0
    for path,items in batches():
        with np.load(path,allow_pickle=False) as f:
            rows=f['meta']
            for (blob,record),meta in zip(items,rows,strict=True):
                r=json.loads(meta)
                assert hashlib.sha256(blob).hexdigest()==r['sha']
                assert all(r[key]==val for key,val in record.items()),path
                n+=1
    print('Image digests and annotations matched to original dataset records',n,flush=True)
