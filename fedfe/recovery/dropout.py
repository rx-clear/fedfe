"""Preflight availability and state transitions shared by dropout experiments."""
from fedfe.core.backend import np
from fedfe.baselines.comparison import aggregate, steps
from fedfe.datasets.meddata import verify
from fedfe.range_check.policy import encode_round

METHODS=['FedAvg','FedProx','FedRep','Dynamic5']
RATES=[0,10,20,30,40,50]
def availability(seed,p,n=50):
    return np.random.default_rng([20261225,seed,447]).random((n,5))>=p/100
def round_step(sites,groups,w,online,*,on_exchange=None):
    ids=np.flatnonzero(online)
    if len(ids)<4:return groups,0,0
    inputs={}
    for i in ids:
        current={m:g[i] for m,g in groups.items()}
        h,*state=current['Dynamic5']
        current['Dynamic5']=(h.astype(state[0].dtype),*state)
        x,y,_,_=sites[i]
        inputs[i]=steps(x,y,current)
    active=w[ids]
    result={}
    for method in METHODS[:3]:
        avg=aggregate([inputs[i][method] for i in ids],active,method)
        if method!='FedRep':
            result[method]=[avg[0]]*5
        else:
            a,c=avg[0][1:3]
            result[method]=[(inputs[i][method][0] if online[i] else g[0],a,c,
                             inputs[i][method][3] if online[i] else g[3])
                            for i,g in enumerate(groups[method])]
    h=groups['Dynamic5'][0][0]
    ds=np.stack([(inputs[i]['Dynamic5'][0]-h.astype(inputs[i]['Dynamic5'][0].dtype)).ravel()
                 for i in ids]).astype(np.float64)
    verify(np.max(np.abs(ds))<=.450001,'Bad dynamic update')
    batch=encode_round(ds)
    j,sc,limit,q=batch.profile,batch.scale,batch.limit,batch.values
    check=np.max(np.abs(q),axis=1)<=limit
    verify(check.all() and len(check)>=4,'Unexpected range rejection')
    if on_exchange is not None:
        on_exchange(groups, inputs, batch)
    head=h+((active@q)/(active.sum()*sc)).reshape(h.shape)
    result['Dynamic5']=[(head,*(inputs[i]['Dynamic5'][1:] if online[i] else v[1:]))
                        for i,v in enumerate(groups['Dynamic5'])]
    return result,j,int(np.max(np.abs(q)))
