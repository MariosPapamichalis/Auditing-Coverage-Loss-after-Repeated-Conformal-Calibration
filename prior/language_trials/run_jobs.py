"""Execute the frozen protocol on any of the prepared benchmark laws."""
from pathlib import Path
import argparse, subprocess, sys, os
base=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('benchmark',choices=['wild','reward','reward_safety','wild_neural'])
p.add_argument('design',choices=['shared','independent'])
p.add_argument('--threads',default=2,type=int)
a=p.parse_args()
seed={'wild':161270,'reward':162270,'reward_safety':163270,'wild_neural':164270}[a.benchmark]+100*(a.design=='independent')
env={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':str(a.threads)}
cmd=[sys.executable,str(base/'engine'/'audit.py'),'--data',str(base/'games'/(a.benchmark+'.npz')),'--out',str(base/'results'/a.benchmark/a.design),'--seed',str(seed),'--threads',str(a.threads),'--design',a.design,'--train','18000','--size','60000','--test','160000','--lower','240000']
subprocess.run(cmd,env=env,check=True)
