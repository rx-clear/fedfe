"""Build nonsecret fixtures from public data using the prior dropout experiment."""
from pathlib import Path
import csv,sys,json,os
from hashlib import sha256
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from backend import init,md,np
import vision,model
from policy import first_fit,select,PROFILES,encode
def main(dest):
    results={}
    for ds in [*md.SETS,*vision.FILES]:
        multi=ds in vision.FILES
        vision.ensure(ds)
        sites,h,s,w=vision.init_vision(ds,101) if multi else init(ds,'non_iid',101)
        d,_=(vision.update10 if multi else model.local_updates)(sites,h,s)
        j=select([first_fit(v) for v in d],5)
        sc,lim=PROFILES[j-1]
        q=encode(d,sc)
        with (root/'results'/ds/'rounds.csv').open(encoding='utf-8-sig') as f:
            row=next(r for r in csv.DictReader(f) if r['seed']=='101' and r['round']=='1' and r['target']=='5')
        assert (lim,sc,int(abs(q).max()))==(31,int(row['scale']),int(row['max_abs_q'])) and lim==int(row['limit'])
        results[ds]=dict(seed=101,round=1,scale=sc,limit=lim,dim=h.size,w=w.tolist(),q=q.tolist(),
                         model_hash=sha256(h.astype('>f8').tobytes()).hexdigest())
        print(ds,h.size,sc,w.sum(),abs(q).max(),flush=True)
    Path(dest).write_text(json.dumps(results,sort_keys=True,indent=1)+'\n')
if __name__=='__main__':main(sys.argv[2])
