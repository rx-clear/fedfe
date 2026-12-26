"""Shared training steps, aggregation and scoring for paired baselines."""
from fedfe.core.backend import model, np
from fedfe.datasets.meddata import verify
from fedfe.range_check.policy import PROFILES, encode, first_fit, select

JOINT=('FedAvg','FedProx')
ALT=('Local','FedRep','FloatHead','MatchedAvg')
METHODS=JOINT+ALT
MU=.1
def params(h,states,dtype):
    return [(h.astype(dtype),*(a.astype(dtype) for a in s)) for s in states]

def aggregate(models,w,method):
    # Parameters in H, A, a, b order. Never modify a shared array in place.
    shared={'Local':(), 'FedRep':(1,2), 'FloatHead':(0,)}.get(method,(0,1,2,3))
    means={j:np.average(np.stack([s[j] for s in models]),axis=0,weights=w).astype(models[0][j].dtype)
           for j in shared}
    return [tuple(means.get(j,x) for j,x in enumerate(p)) for p in models]

def gradient(z,h,b,y):
    g=model.prob(z@h+b)
    if h.shape[1]==1:g[:,0]-=y
    else:g[np.arange(len(y)),y]-=1
    g/=len(y)
    return g

def steps(x,y,starts,mu=MU):
    """Stack independent encoder matrices for BLAS. Each loss uses only its own columns."""
    current=starts.copy()
    for t in range(3):
        names=list(starts) if t==0 else list(JOINT)
        parts=[current[m] for m in names]
        allz=x@np.concatenate([a for h,a,c,b in parts],axis=1)
        dz=np.empty_like(allz)
        rest=[]
        for j,(m,(h,a,c,b)) in enumerate(zip(names,parts)):
            sl=slice(16*j,16*(j+1))
            z=np.tanh(allz[:,sl]+c)
            if m in JOINT:
                g=gradient(z,h,b,y)
                dh=z.T@g
                db=g.sum(axis=0)
                nh=h-.10*dh
                nb=b-.10*db
            else:
                nh,nb=h,b
                for _ in range(3):
                    g=gradient(z,nh,nb,y)
                    nh=nh-.15*(z.T@g)
                    nb=nb-.15*g.sum(axis=0)
                g=gradient(z,nh,nb,y)
            v=(g@(h if m in JOINT else nh).T)*(1-z*z)
            dz[:,sl]=v
            rest.append((nh,c-.10*v.sum(axis=0),nb))
        grad=x.T@dz
        for j,(m,(h,a,c,b)) in enumerate(zip(names,parts)):
            nh,nc,nb=rest[j]
            new=(nh,a-.10*grad[:,16*j:16*(j+1)],nc,nb)
            if m=='FedProx' and mu:
                new=tuple(v-(.10*mu)*(old-anchor) for v,old,anchor in zip(new,current[m],starts[m]))
            current[m]=new
    return current

def cm_scores(cm):
    v=cm.diagonal()
    return (float(v.sum()/cm.sum()*100),float(np.mean(2*v/np.maximum(cm.sum(0)+cm.sum(1),1))*100))

def pred(x,p):
    h,a,c,b=p
    logits=np.tanh(x@a+c)@h+b
    return (logits[:,0]>=0).astype(int) if logits.shape[1]==1 else np.argmax(logits,axis=1)

def metrics(sites,models,global_only=False):
    nc=max(2,models[0][0].shape[1])
    def confusion(i,j):
        _,_,x,y=sites[j]
        p=pred(x,models[i])
        return np.bincount(nc*y+p,minlength=nc*nc).reshape(nc,nc)
    local=[confusion(i,i) for i in range(5)]
    pool=sum(local)
    if global_only:common=[pool]*5
    else:common=[sum(local[i] if i==j else confusion(i,j) for j in range(5)) for i in range(5)]
    la=np.array([cm_scores(a)[0] for a in local])
    avg,avg_f=np.mean([cm_scores(a) for a in common],axis=0)
    acc,f1=cm_scores(pool)
    return dict(accuracy_pct=acc,macro_f1_pct=f1,common_accuracy_pct=avg,common_macro_f1_pct=avg_f,
                min_site_pct=la.min(),mean_site_pct=la.mean()),local,common

def dynamic_binary(sites,h,states,w,rounds):
    for _ in range(rounds):
        d,s=model.local_updates(sites,h,states)
        j=select([first_fit(u) for u in d],5)
        scale,limit=PROFILES[j-1]
        q=encode(d,scale)
        verify(np.max(np.abs(q))<=limit,'Unexpected rejection')
        h=h+((w@q)/(w.sum()*scale)).reshape(h.shape)
        states=s
    return [(h,*st) for st in states]
