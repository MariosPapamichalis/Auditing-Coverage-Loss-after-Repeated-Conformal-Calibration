"""Memory-bounded ImageNet preprocessing; identical decisions to generator.prepare.

The .npz stores uncompressed, C-order float32 logits. Seek directly to its .npy
payload to read small chunks. Retain all rows' five true-label scores and the
public rows of the ScorePool needed by its existing exact width calculation.
"""
import argparse
import struct
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'prospective'))
from generator import MENU_NAMES, ScorePool


def mapped_logits(path):
    with np.load(path, allow_pickle=False) as archive:
        labels = archive['labels']
    with ZipFile(path) as archive:
        member = archive.getinfo('logits.npy')
        assert member.compress_type==ZIP_STORED
    with open(path, 'rb') as stream:
        stream.seek(member.header_offset)
        header=struct.unpack('<4s5H3I2H',stream.read(30))
        stream.seek(header[-2]+header[-1],1)
        version = np.lib.format.read_magic(stream)
        if version!=(1,0):
            raise ValueError(f'Unexpected NPY version {version}')
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
        assert not fortran and shape[0]==len(labels) and dtype==np.float32
        start = stream.tell()
    return np.memmap(path,mode='r',dtype=dtype,shape=shape,offset=start),labels


def prepare(path,output_dir,split_seed):
    raw,labels = mapped_logits(path)
    n,k = raw.shape
    ids = np.random.default_rng(split_seed).permutation(n)
    cuts = [n*pct//100 for pct in (10,30,50,65)]
    public,development,evaluation,dev_outcome,final_outcome = np.split(ids,cuts)
    ind = np.full(n,-1)
    ind[public] = np.arange(len(public))
    menu = [ScorePool.names.index(name) for name in MENU_NAMES]
    truth = np.empty((n,len(menu)),dtype=np.float32)
    generator = np.random.default_rng(777)
    public_pool = object.__new__(ScorePool)
    public_pool.n,public_pool.k=len(public),k
    public_pool.p=np.empty((len(public),k),dtype=np.float32)
    public_pool.aps=np.empty_like(public_pool.p)
    for key in ('u','inv_temper'):
        setattr(public_pool,key,np.empty(len(public),dtype=np.float32))
    for off in range(0,n,512):
        end=min(off+512,n)
        cp=ScorePool(raw[off:end],labels[off:end],input_kind='logits',seed=generator)
        truth[off:end]=cp.true_scores[:,menu]
        idx=ind[off:end];keep=idx>=0
        for key in ('p','aps','u','inv_temper'):
            getattr(public_pool,key)[idx[keep]]=getattr(cp,key)[keep]
    public_pool.rank_axis=cp.rank_axis
    public_pool.reg_axis=cp.reg_axis
    bank=public_pool.widths(np.arange(len(public)))
    both=np.r_[development,evaluation]
    scores=np.ascontiguousarray(truth[both])
    widths=np.column_stack([bank.mean(j,scores[:,s]) for s,j in enumerate(menu)])
    ndev=len(development)
    output_dir.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(output_dir/'bank.npz',dev_scores=scores[:ndev],dev_widths=widths[:ndev],
                        eval_scores=scores[ndev:],eval_widths=widths[ndev:],menu=np.asarray(MENU_NAMES))
    for indexes,name in [(dev_outcome,'development_outcomes'),(final_outcome,'outcomes')]:
        np.savez_compressed(output_dir/(name + '.npz'),sorted_scores=np.sort(truth[indexes],axis=0),menu=np.asarray(MENU_NAMES))
    np.savez_compressed(output_dir/'partitions.npz',public=public,dev_private=development,eval_private=evaluation,
                        dev_outcome=dev_outcome,eval_outcome=final_outcome)
    print(f'Prepared {n} rows on five disjoint pools: {[len(v) for v in (public,development,evaluation,dev_outcome,final_outcome)]}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--split-seed',type=int,default=20261206)
    args=parser.parse_args()
    prepare(args.input,args.out,args.split_seed)
