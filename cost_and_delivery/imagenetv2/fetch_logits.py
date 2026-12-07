"""Fetch Hekler's ConvNeXt-B ImageNet logits and aligned labels from DOI 10.5281/zenodo.15229730."""
import argparse
import concurrent.futures
import hashlib
import json
import struct
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = "convnext_base.fb_in22k_ft_in1k"
RECORD = 'https://zenodo.org/api/records/15229730'
FILES = {'imagenet':'imagenet_outputs.zip','imagenetv2':'imagenet_v2_outputs.zip'}
EXPECTED_SHA256 = {'imagenet': '241bb01be3e91e3c4175b93cff3dc68f50f13a06601c5c28cc6d605a69ee3e97', 'imagenetv2': 'fe1d32a57e044f5c3e1863b96be682133e6cb8287f6ced7a5cf75962b68b1ae0'}
CHUNK_BYTES = 4 * 1024**2


def fetch(url, start, end):
    for retry in range(4):
        try:
            req = urllib.request.Request(url + f'?slice={start}-{end}',
                headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(req,timeout=55) as response:
                if response.status != 206 or not response.headers['Content-Range'].startswith(f'bytes {start}-{end}/'):
                    raise RuntimeError('Unexpected HTTP range response')
                body = response.read()
                if len(body) != end-start+1:
                    raise RuntimeError('Truncated HTTP range')
                return body
        except Exception as exc:
            print('retry', start, end, str(exc),flush=True)
            if retry == 3: raise
            time.sleep(1.5**retry)


def selected_member(dataurl, size):
    tail = fetch(dataurl, size-8192,size-1)
    offset=tail.index(b'PK\x01\x02')
    while offset>=0:
        header=struct.unpack_from('<4s6H3I5H2I',tail,offset)
        name=tail[offset+46:offset+46+header[10]].decode()
        if name==MODEL+'_output.safetensors':
            break
        offset=tail.find(b'PK\x01\x02',offset+46+header[10])
    else: raise ValueError('Missing model')
    checksum,packed_size,unpacked_size=header[7:10]
    start=header[-1]
    loc=struct.unpack('<4s5H3I2H',fetch(dataurl,start,start+29))
    assert loc[0]==b'PK\x03\x04' and loc[3]==zipfile.ZIP_DEFLATED
    first=start+30+loc[-1]+loc[-2]
    blocks=[(off,min(off+CHUNK_BYTES,first+packed_size)-1) for off in range(first,first+packed_size,CHUNK_BYTES)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        def get(block):
            return fetch(dataurl,*block)
        decompressor=zlib.decompressobj(-15)
        result=bytearray()
        for block in pool.map(get, blocks):
            result.extend(decompressor.decompress(block))
        result.extend(decompressor.flush())
    assert len(result)==unpacked_size and zlib.crc32(result)==checksum
    return result, name


def tensors(data):
    count=struct.unpack_from('<Q',data)[0]
    meta=json.loads(data[8:8+count])
    tensors={}
    for name,spec in meta.items():
        if name=='__metadata__': continue
        begin,end=spec['data_offsets']
        dtype={'F32':'<f4','I64':'<i8','F64':'<f8','F16':'<f2'}[spec['dtype']]
        vals=np.frombuffer(data,dtype=dtype,offset=8+count+begin,count=(end-begin)//np.dtype(dtype).itemsize)
        tensors[name]=vals.reshape(tuple(spec['shape']))
    return tensors,meta


def main(dataset):
    with urllib.request.urlopen(RECORD,timeout=30) as r: record=json.load(r)
    f=next(s for s in record['files'] if s['key']==FILES[dataset])
    data,member=selected_member(f['links']['self'],f['size'])
    if hashlib.sha256(data).hexdigest() != EXPECTED_SHA256[dataset]:
        raise ValueError("Unexpected source model member digest.")
    arr,meta=tensors(data)
    print(dataset,[(k,a.shape,a.dtype) for k,a in arr.items()],flush=True)
    target=ROOT/(dataset+'_convnext.npz')
    # Concatenate the two disjoint halves of the same native dataset, preserving the
    # archive order within each named half. Dataset identity is verified separately.
    keys=['val','test']
    mats=[];labs=[]
    for key in keys:
        mat=next(v for k,v in arr.items() if (key in k) and ('logit' in k or 'output' in k))
        y=next(v for k,v in arr.items() if (key in k) and ('label' in k or 'target' in k)).reshape(-1)
        assert mat.shape==(len(y),1000) and np.isfinite(mat).all()
        assert y.min()>=0 and y.max()<1000
        mats.append(mat);labs.append(y)
    if dataset=='imagenetv2':
        # The V2 archive stores a separate validation reference to ImageNet and V2 test data.
        # Publish the V2 test split only.
        mats=mats[-1:];labs=labs[-1:]
    x=np.concatenate(mats)
    y=np.concatenate(labs)
    np.savez(target,logits=x.astype(np.float32,copy=False),labels=y.astype(np.int64,copy=False))
    provenance=dict(source='https://doi.org/10.5281/zenodo.15229730',upstream_archive=f['key'],
        archive_checksum=f['checksum'],source_license='CC-BY-4.0',member=member,
        member_sha256=hashlib.sha256(data).hexdigest(),tensor_spec=meta,model=MODEL,
        published_rows=int(y.size),published_tensor_order=['test'] if dataset=='imagenetv2' else keys,
        row_order='unchanged within each selected source tensor',logits_sha256=hashlib.sha256(x.data).hexdigest(),
        labels_sha256=hashlib.sha256(y.data).hexdigest(),npz_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (ROOT/(dataset+'_provenance.json')).write_text(json.dumps(provenance,indent=2)+'\n')
    print(target,x.shape,float((x.argmax(axis=1)==y).mean()),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=FILES)
    main(parser.parse_args().dataset)
