from pathlib import Path
import urllib.request as u
import hashlib,json,shutil,gzip,re,csv,sys
from concurrent.futures import ThreadPoolExecutor
CIFAR=['resnet110','resnet110_SD','resnet_wide32']
IMAGE=['mobilenet_v3_small','resnet152']
COMMIT='91f056361d65b972c9defd7193fe393f3018ebd5'
IMCOM='e08bd7a1b37e8fbf9916a141626f5a27027feb62'
def obtain(root,tag):
 if tag in CIFAR:
  path=f'logits/probs_{tag}_c100_logits.p';url=f'https://media.githubusercontent.com/media/markus93/NN_calibration/{COMMIT}/{path}'
  pointer=u.urlopen(f'https://raw.githubusercontent.com/markus93/NN_calibration/{COMMIT}/{path}',timeout=30).read(400)
  h=re.search(rb'sha256:([a-f0-9]{64})',pointer).group(1).decode()
 else:
  path=f'imagenet1k/val/{tag}-IMAGENET1K_V1-imagenet1k-val.csv.gz'
  lis=json.load(u.urlopen(f'https://huggingface.co/api/datasets/ViGeng/prediction-datasets/tree/{IMCOM}/imagenet1k/val',timeout=30))
  h=next(x['lfs']['oid'] for x in lis if x['path']==path)
  url=f'https://huggingface.co/datasets/ViGeng/prediction-datasets/resolve/{IMCOM}/{path}'
 f=root/tag
 if not f.exists():
  with u.urlopen(url,timeout=90) as s,open(f.with_suffix('.downloading'),'wb') as o:shutil.copyfileobj(s,o)
  f.with_suffix('.downloading').replace(f)
 assert hashlib.file_digest(open(f,'rb'),'sha256').hexdigest()==h
 print(tag,h,f.stat().st_size,flush=True)
 return dict(tag=tag,sha256=h,url=url)
if __name__=='__main__':
 root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
 with ThreadPoolExecutor(5) as x: z=list(x.map(lambda k:obtain(root,k),CIFAR+IMAGE))
 Path(__file__).with_name('provenance.json').write_text(json.dumps(z,indent=2))
