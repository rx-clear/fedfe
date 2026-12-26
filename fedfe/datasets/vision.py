"""Official 10-class benchmarks. Images stay uint8 until assigned to a client."""
from fedfe.datasets import meddata as md
from fedfe.paths import CONFIGS
import os,gzip,struct,tarfile,hashlib,json
from pathlib import Path
from urllib.request import urlopen
from functools import lru_cache
import numpy as np
from fedfe.datasets.meddata import verify
ROOT=Path(os.environ.get('VISION_ROOT',md.DATA)).resolve()
BASE='https://storage.googleapis.com/tensorflow/tf-keras-datasets/'
CIFAR='https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz'
FILES={
 'MNIST':{'mnist.npz':'731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'},
 'Fashion-MNIST':{'train-images-idx3-ubyte.gz':'8d4fb7e6c68d591d4c3dfef9ec88bf0d',
                  'train-labels-idx1-ubyte.gz':'25c81989df183df01b3e8a0aad5dffbe',
                  't10k-images-idx3-ubyte.gz':'bef4ecab320f06d8554ea6380940ec79',
                  't10k-labels-idx1-ubyte.gz':'bb300cfdad3c16e7a12a480ee83cd310'},
 'CIFAR-10':{'cifar-10-binary.tar.gz':'c32a1d4ab5d03f1284b67883e8d87530'}}
SIZES={'MNIST':(60000,10000,784),'Fashion-MNIST':(60000,10000,784),'CIFAR-10':(50000,10000,3072)}

def ensure(ds,download=False):
    if ds not in FILES:
        return md.ensure_file(ds,download)
    manifest={x['file']:x for x in json.loads((CONFIGS/'sources.json').read_text())[ds]['files']}
    for fname,digest in FILES[ds].items():
        path=ROOT/fname
        if not path.exists() and not download:
            raise FileNotFoundError(f'Missing {path}. Run python -m fedfe prepare --datasets {ds}')
        if not path.exists():
            ROOT.mkdir(parents=True,exist_ok=True)
            url=CIFAR if ds=='CIFAR-10' else BASE+fname
            tmp=path.with_suffix(path.suffix+'.partial')
            with urlopen(url,timeout=600) as response,tmp.open('wb') as out:
                while block:=response.read(1024*1024):
                    out.write(block)
                    verify(out.tell()<=175000000,'File too large')
        else: tmp=path
        with tmp.open('rb') as f:
            sha=hashlib.file_digest(f,'sha256').hexdigest()
            verify(sha==manifest[fname]['sha256'],f'SHA-256 mismatch {tmp}')
            if len(digest)==64:
                got=sha
            else:
                f.seek(0)
                got=hashlib.file_digest(f,lambda:hashlib.md5(usedforsecurity=False)).hexdigest()
        verify(got==digest, f'Dataset checksum mismatch {tmp}')
        if tmp!=path:tmp.replace(path)

def read_idx(name,n,images):
    with gzip.open(ROOT/name,'rb') as z:
        header=(2051,n,28,28) if images else (2049,n)
        verify(struct.unpack('>'+str(len(header))+'I',z.read(4*len(header)))==header,'IDX header')
        a=np.frombuffer(z.read(),np.uint8)
    return a.reshape(n,784) if images else a.reshape(n)

def cifar_pools():
    expected={f'data_batch_{i}.bin':i-1 for i in range(1,6)}
    expected['test_batch.bin']=5
    data=np.empty((60000,3073),np.uint8)
    seen=set()
    with tarfile.open(ROOT/'cifar-10-binary.tar.gz','r|gz') as tar:
        for member in tar:
            name=member.name.rsplit('/',1)[-1]
            if name not in expected:continue
            verify(member.isfile() and member.size==30730000 and name not in seen,'CIFAR batch mismatch')
            seen.add(name)
            start=10000*expected[name]
            data[start:start+10000]=np.frombuffer(tar.extractfile(member).read(),np.uint8).reshape(10000,3073)
    verify(seen==set(expected),'Missing CIFAR batches')
    return [(pool[:,1:],pool[:,0]) for pool in [data[:50000],data[50000:]]]

@lru_cache(maxsize=1)
def pools(ds):
    if ds=='MNIST':
        with np.load(ROOT/'mnist.npz',allow_pickle=False) as d:
            pairs=[(d['x_'+tag].reshape(n,784),d['y_'+tag]) for tag,n in [('train',60000),('test',10000)]]
    elif ds=='Fashion-MNIST':
        pairs=[(read_idx(tag+'-images-idx3-ubyte.gz',n,True),read_idx(tag+'-labels-idx1-ubyte.gz',n,False))
               for tag,n in [('train',60000),('t10k',10000)]]
    else:
        verify(ds=='CIFAR-10','Unknown dataset')
        pairs=cifar_pools()
    features=SIZES[ds][-1]
    for (x,y),n in zip(pairs,SIZES[ds][:2],strict=True):
        verify(x.dtype==np.uint8 and x.shape==(n,features) and y.shape==(n,) and
               np.array_equal(np.unique(y),np.arange(10)),'Unexpected image/label shape')
        if ds!='MNIST':verify(np.all(np.bincount(y)==n//10),'Class totals')
    return pairs

def init_vision(ds,seed):
    from fedfe.core.backend import model
    N, split_counts, initial = model.N, model.split_counts, model.initial
    train,test=pools(ds)
    rng=np.random.default_rng(seed+1000)
    for _ in range(10000):
        p=rng.dirichlet(np.full(N,.5),size=10)
        counts=np.stack([split_counts(int(np.sum(train[1]==c)),q) for c,q in enumerate(p)])
        if counts.sum(axis=0).min()>=25:break
    else:raise ValueError('Client split infeasible')
    pairs=[];rows=[]
    for x,y in (train,test):
        chunks=[[] for _ in range(N)]
        for c,q in enumerate(p):
            ids=rng.permutation(np.flatnonzero(y==c))
            for pieces,part in zip(chunks,np.split(ids,np.cumsum(split_counts(len(ids),q))[:-1]),strict=True):
                pieces.append(part)
        groups=[np.concatenate(g) for g in chunks]
        verify(np.array_equal(np.sort(np.concatenate(groups)),np.arange(len(y))) and min(map(len,groups))>0,'Partition error')
        pairs.append([(x[idx].astype(np.float32)/np.float32(255.),y[idx].astype(np.int64)) for idx in groups])
    sites=[a+b for a,b in zip(*pairs,strict=True)]
    h,states=initial(sites,ds,seed)
    verify(h.shape==(16,10),'Head shape')
    states=[tuple(x.astype(np.float32) for x in state) for state in states]
    return sites,h,states,np.array([len(d[1]) for d in sites],dtype=np.int64)

def update10(sites,h,states):
    # Same full-batch local equations as model.site_step, float32 locally.
    # Compute scalar times the gradient after the GEMM, avoiding a full-sized copy of X.
    from fedfe.core.backend import model
    prob = model.prob
    steps=[]; candidates=[]
    head=h.astype(np.float32)
    for (x,y,_,_), (a,c,b) in zip(sites,states,strict=True):
        z=np.tanh(x@a+c)
        idx=np.arange(len(y))
        hi=head.copy()
        for k in range(4):
            g=prob(z@hi+b)
            g[idx,y]-=1
            g/=len(y)
            if k<3:
                hi=hi-.15*(z.T@g)
                b=b-.15*g.sum(axis=0)
        da=(g@hi.T)*(1-z*z)
        steps.append((hi-head).ravel())
        candidates.append((a-.10*(x.T@da),c-.10*da.sum(axis=0),b))
    return np.stack(steps).astype(np.float64),candidates

def evaluate10(sites,h,states):
    from fedfe.core.backend import model
    evaluate = model.evaluate
    score=evaluate(sites,h,states)
    true=np.concatenate([d[3] for d in sites])
    pred=np.concatenate([(np.tanh(d[2]@a+c)@h+b).argmax(axis=1)
                         for d,(a,c,b) in zip(sites,states,strict=True)])
    cf=np.bincount(true*10+pred,minlength=100).reshape(10,10)
    verify(abs(np.trace(cf)/cf.sum()-score['accuracy'])<1e-12,'Accuracy mismatch')
    verify(abs(np.mean(2*cf.diagonal()/(cf.sum(0)+cf.sum(1)))-score['macro_f1'])<1e-12,'F1 mismatch')
    metrics=[]
    for a,c,b in states:
        pp=np.concatenate([(np.tanh(d[2]@a+c)@h+b).argmax(axis=1) for d in sites])
        cm=np.bincount(true*10+pp,minlength=100).reshape(10,10)
        metrics.append((float(np.mean(pp==true)),float(np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))))))
    common=np.mean(metrics,axis=0)
    return score,100*common[0],100*common[1],cf
