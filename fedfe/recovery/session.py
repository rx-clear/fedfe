"""TLS benchmark sessions for the FedFE recovery measurements."""
from fedfe.paths import CONFIGS
from fedfe.crypto.verification import verification_pool
from fedfe.crypto import ciphertext_sum
from fedfe.sources import REV, crypto_modules
P, bp = crypto_modules()
from py_ecc.bls.point_compression import compress_G1,compress_G2,decompress_G1,decompress_G2
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey,Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from fedfe.recovery import manifest, wire
from fedfe.recovery.admission import admit
import ssl,socket,sys,tempfile,time,multiprocessing as mp,platform,json,random,csv,msgpack,cryptography,py_ecc
import os
from secrets import token_bytes
from time import perf_counter_ns as ns,process_time_ns as cpu
from pathlib import Path
from contextlib import ExitStack, contextmanager
from statistics import median
from threading import Lock
digest, signed, valid, require, enc = P.digest, P.signed, P.valid, P.require, P.enc
U=P.U
T=P.T
FIX=json.loads((CONFIGS/'fixtures.json').read_text())
# Accepted updates, disconnects after freeze, deliberately delayed first deliveries, silent peers.
CASES={'all5':(5,0,0,0),'off1':(5,1,0,0),'off2':(5,2,0,0),
       'off2_gap1':(5,2,1,0),'off2_gap3':(5,2,3,0),'off3':(5,3,0,0),
       'four':(4,0,0,0),'four_off1':(4,1,0,0),'four_off1_gap1':(4,1,1,0),
       'four_off2':(4,2,0,0),'silent1':(5,1,0,1),'off1_gap1':(5,1,1,0)}
DEFAULT_CASES=list(CASES)
# These case tags are the same length as "off2" so the configuration traffic is identical.
CACHE_LOSS={'clr1':(5,2,1,0),'clr3':(5,2,3,0)}
CASES.update(CACHE_LOSS)
_ROSTER_LOCK = Lock()


def case_parameters(case, count):
    if case in ('drop40','drop60'):
        require(count in (5,10,20),'Expected a supported training cohort')
        return (count, count * (2 if case=='drop40' else 3) // 5, 0, 0)
    if case in ('all_on','drop20','repair'):
        # A separate stress case forces one retransmission with exactly T responders.
        return (count, {'all_on':0,'drop20':count//5,'repair':count-T}[case],
                int(case=='repair'), 0)
    require(count==len(U),'Fixture cases require the original participant count')
    return CASES[case]


def policy(regid,sid,ds,f,case,full,compact=False):
    domain='FedFE-transport-compact-v1' if compact else 'FedFE-transport-v1'
    return digest(domain,regid,sid,ds,f['model_hash'],f['dim'],f['scale'],
                  P.L,P.H,f['w'],T,P.F,case,int(full))


def ms(start):return (ns()-start)/1e6
def enc1(g):return int(compress_G1(g)).to_bytes(48,'big')
def dec1(b):return decompress_G1(int.from_bytes(b,'big'))
def enc2(g):return b''.join(int(v).to_bytes(48,'big') for v in compress_G2(g))
def dec2(b):return decompress_G2(tuple(int.from_bytes(b[i:i+48],'big') for i in (0,48)))
def pubs(keys):return {i:Ed25519PublicKey.from_public_bytes(k) for i,k in enumerate(keys)}
def directory(system,keys):
    return digest('directory',system,keys[0],tuple((i,keys[i],i) for i in P.U))
def compute_a(config):
    return tuple(tuple(P.h1(config,'key',b,j) for j in range(2)) for b in range(2))
def compute_v(gamma):return tuple(P.h2(gamma,'mask',j) for j in range(2))
def public(dim,regid,sid,gamma,i,A,K):
    return bp.Public('joint',dim,32,regid,digest(1,1,sid),gamma,i,A,K,P.J)
def declare(parties,config,pk,compact=False):
    U=P.U
    reg={};manifests={};stamps={};keys={};C={}
    require(len(parties)==len(U),'directory length')
    for i,(krow,crow,listed,sig) in zip(U,parties,strict=True):
        keys[i]=tuple(map(dec1,krow));C[i]=tuple(map(dec1,crow))
        reg[i]=digest('reg',config,i,keys[i],C[i])
        manifests[i]=listed;stamps[i]=sig
        if compact:
            require(type(listed) is bytes and len(listed)==manifest.WIDTH and
                    valid(pk[i],sig,manifest.SIGNATURE,reg[i],U,listed),'root signature')
        else:
            require([x[0] for x in listed]==[j for j in U if j!=i] and
                    valid(pk[i],sig,'manifest',reg[i],listed),'manifest signature')
    gamma=digest('ready-compact-v1' if compact else 'ready',config,[(i,reg[i],manifests[i],stamps[i]) for i in U])
    return reg,manifests,stamps,keys,C,gamma
def aad(config,i,j,reg,ek):
    return enc(('vss-v2',config,i,j,j,reg,ek[i].public_bytes_raw(),ek[j].public_bytes_raw()))
def proof_engine(name):
    """Only local experiment configuration can select a range proof implementation."""
    if name == "py_ecc":
        return bp
    if name != "pyblst" or bp.__name__ != "fedfe.crypto.block_proof":
        raise ValueError("pyblst requires the bundled proof backend")
    from fedfe.crypto import native_proof
    return native_proof


def ecc_upload(i,x,regid,sid,gamma,A,K,batch,w,sk,proof_module=bp):
    pub=public(len(x),regid,sid,gamma,i,A,K)
    cts=proof_module.prove(pub,batch['s'],x)
    v=compute_v(gamma)
    s=batch['s'];vec=batch['m']
    D=tuple(P.add(P.mul(P.G2,w*s[j]),m) for j,m in enumerate(P.mask(vec,v)))
    pi=P.prove_lin((gamma,'dk',i,w),P.dk_rows(A,v,w),(*K,batch['commitments'][0],*D),(*s,*vec))
    body=(gamma,'up',i,cts,D,pi)
    proof=[int(v).to_bytes(32,'big') for v in (pi[0],*pi[1])]
    return [cts,list(map(enc2,D)),proof,signed(sk,*body)]
def authenticate_upload(data,i,gamma,A,K,C,V,w,pk):
    """Check identity and key share. Range proofs are required separately before freeze."""
    cts,darr,proof,sig=data
    D=tuple(map(dec2,darr));c,*z=[int.from_bytes(x,'big') for x in proof];pi=(c,tuple(z))
    body=(gamma,'up',i,cts,D,pi)
    require(valid(pk[i],sig,*body),'Bad upload identity')
    require(P.check_lin((gamma,'dk',i,w),P.dk_rows(A,V,w),(*K[i],C[i][0],*D),pi,7),'Key share validation')
    require(len(cts)==2 and all(type(x) is bytes for x in cts),'Ciphertext and proof encoding')
    return body,sig

def client_round(ch,i,sk,pk,system,regid,trainer=None,proof_module=bp):
    U=P.U
    if trainer is not None:
        f=trainer.begin(ch,i,sk,pk,regid)
    req=ch.recv()
    ds,case,full,sid,base,bsig=req
    if trainer is None:
        f=FIX[ds]
    else:
        require(full and (sid,ds,case)==trainer.context,'Training session mismatch')
    w=f['w'][i-1]
    m,post,_,silent=case_parameters(case,len(U))
    compact=trainer is not None and trainer.directory=='compact'
    require(base==policy(regid,sid,ds,f,case,full,compact),'Wrong policy parameters')
    require(valid(pk[0],bsig,'policy',base),'policy')
    P.DIM=f['dim'];P.SCALE=f['scale']
    store=P.LocalSlots(i);store.fill(regid);batch=store.take(regid,(1,sid))
    ep=batch['eph']
    proposal=[i,w,ep.public_key().public_bytes_raw()]
    ch.send([proposal,signed(sk,'weight',base,*proposal)])
    votes,cert=ch.recv()
    require(len(votes)==len(U),'Weight roster size')
    for idx,(v,sig) in enumerate(votes,1):
        require(v[:2]==[idx,f['w'][idx-1]] and valid(pk[idx],sig,'weight',base,*v),'vote')
    config=digest('agreed',base,votes)
    require(votes[i-1][0]==proposal and valid(pk[0],cert,'round-0',config),'round cert')
    ek={v[0]:X25519PublicKey.from_public_bytes(v[2]) for v,_ in votes}
    A=compute_a(config)
    K=tuple(P.lin(b,batch['s']) for b in A)
    C=batch['commitments']
    r=digest('reg',config,i,K,C)
    packets=[]
    for j in U:
        if i==j:continue
        ad=aad(config,i,j,r,ek)
        key=P.sealkey(ep,ek[j],ad,config)
        nonce=token_bytes(12)
        ct=ChaCha20Poly1305(key).encrypt(nonce,P.scalar_bytes(batch['values'][j]),ad)
        packets.append([j,nonce+ct])
    krow,crow=list(map(enc1,K)),list(map(enc1,C))
    if compact:
        root,_=manifest.build(U,i,packets)
        stamp=signed(sk,manifest.SIGNATURE,r,U,root)
        own=[krow,crow,root,stamp]
        ch.send([[krow,crow,stamp],packets])
    else:
        listed=[[j,digest(data)] for j,data in packets]
        ch.send([[krow,crow,listed,signed(sk,'manifest',r,listed)],packets])
    directory_data,ready,first=ch.recv()
    if compact:
        directory_data,expected=manifest.restore(U,i,own,directory_data)
    regs,man,stamps,keys,comm,gamma=declare(directory_data,config,pk,compact)
    require(regs[i]==r and valid(pk[0],ready,'round-1',gamma),'ready')
    if not compact:
        expected={j:dict(man[j])[i] for j in U if j!=i}
    shares={i:batch['values'][i]}
    def deliver(origin,data):
        require(origin in expected and len(data)==188 and digest(data)==expected[origin],'packet binding')
        if compact:
            require(valid(pk[origin],stamps[origin],manifest.SIGNATURE,regs[origin],U,man[origin]),'root binding')
        else:
            require(valid(pk[origin],stamps[origin],'manifest',regs[origin],man[origin]),'manifest binding')
        ad=aad(config,origin,i,regs[origin],ek)
        key=P.sealkey(ep,ek[origin],ad,config)
        raw=ChaCha20Poly1305(key).decrypt(data[:12],data[12:],ad)
        vec=P.scalar_read(raw)
        require(P.check_share(comm[origin],i,vec),'VSS share check')
        require(origin not in shares or shares[origin]==vec,'conflict')
        shares[origin]=vec
    for who,data in first:deliver(who,data)
    ch.send(['ready',signed(sk,'accepted-cache',gamma,i)])
    if i>m:return
    require(ch.recv()==['upload'],'unexpected order')
    if full:
        values=f['q'][i-1] if trainer is None else trainer.encoded
        started=ns()
        packet=ecc_upload(i,values,regid,sid,gamma,A,K,batch,w,sk,proof_module)
        # Fixed-width telemetry stays outside the signed upload. It is never a decision input.
        ch.send(packet if trainer is None else [packet,(ns()-started).to_bytes(8,'big')])
    else:ch.send([signed(sk,'recovery-only',gamma,i)])
    tau,freeze_sig,members,ids=ch.recv()
    if trainer is not None:
        require(tuple(members)==U and ids[i-1][0]==i,'Training roster')
    weights=tuple(f['w'][j-1] if j in members else 0 for j in U)
    require(i in members and tau==digest('freeze',gamma,members,weights,sum(weights),ids)
         and valid(pk[0],freeze_sig,'freeze',tau),'freeze')
    if trainer is not None:
        trainer.freeze()
    # This control covers an initially successful delivery, followed by a local cache miss.
    if case in CACHE_LOSS and i<=CASES[case][2]:
        require(m in shares,'initial delivery absent')
        del shares[m]
    ch.send([signed(sk,'ack',tau,i)])
    require(ch.recv()==['status',tau],'status request')
    if i>m-post:
        if silent:
            try:ch.recv()
            except (EOFError,ConnectionError):pass
        return
    def status():
        miss=[k for k in members if k not in shares]
        ch.send([miss,signed(sk,'missing',tau,i,miss)])
    status()
    cmd=ch.recv()
    if cmd[0]=='stop':return
    require(cmd[0]=='check','expected repair')
    tick=ns();start_cpu=cpu()
    for who,data in cmd[1]:
        require(who in members,'not accepted')
        deliver(who,data)
    verify_cost=ms(tick);spent=(cpu()-start_cpu)/1e6
    status()
    cmd=ch.recv()
    if cmd[0]=='stop':return
    eligible,permit=cmd
    release=digest('release',tau,eligible)
    require(i in eligible and len(set(eligible))>=T and set(eligible)<=set(members) and
            valid(pk[0],permit,release) and all(k in shares for k in members),'permit')
    v=P.vsum(shares[k] for k in members)
    ch.send([P.scalar_bytes(v),signed(sk,'answer',release,i,v)])
    # Side information for timing travels only after R3. No shares or keys in the report.
    cmd=ch.recv()
    require(cmd==['stats'],'stats control')
    ch.send([verify_cost,spent])

def worker(i,port,pem,pipe,count,roster,trainer,proof_backend):
    engine=proof_engine(proof_backend)
    P.U=roster
    ctx=wire.client_context(pem)
    system,_=P.setup_system()
    sk=Ed25519PrivateKey.generate()
    pipe.send([sk.public_key().public_bytes_raw(),os.getpid()])
    names=pipe.recv()
    pk=pubs(names);regid=directory(system,names)
    for _ in range(count):
        require(pipe.recv()=='new','bad experiment schedule')
        with socket.create_connection(('127.0.0.1',port),timeout=120) as raw:
            ch=wire.Channel(raw,ctx,False)
            ch.send([i])
            client_round(ch,i,sk,pk,system,regid,trainer,engine)
    pipe.close()

def recover(ch,case,S,tau,pk,sk,C,cache,deadline,row):
    """Only after all accepted clients have acknowledged the freeze."""
    m,d,g,silent=case_parameters(case,len(P.U))
    online={};gaps={}
    a=wire.snapshot(ch);t0=ns();c0=cpu()
    for j in S:ch[j].send(['status',tau])
    def status(j):
        miss,sig=ch[j].recv()
        require(set(miss)<=set(S) and len(miss)==len(set(miss)) and valid(pk[j],sig,'missing',tau,j,miss),'gap signature')
        return miss
    cutoff=time.monotonic()+deadline/1000
    for j in S:
        ch[j].sock.settimeout(max(.001,cutoff-time.monotonic()))
        try:gaps[j]=status(j);online[j]=ch[j]
        except (EOFError,ConnectionError,socket.timeout):pass
        finally:ch[j].sock.settimeout(1800)
    plan=P.repair_plan(gaps,T)
    t1=ns();b=wire.snapshot(ch)
    row.update(status_ms=(t1-t0)/1e6,online=len(online),reported_gaps=sum(map(len,gaps.values())),resends=len(plan or []),
               resent_inner_B=sum(len(cache[key]) for key in (plan or [])),responders=0,verified_answers=0,
               cache_check_cpu_ms=0.,cache_check_wall_ms=0.,max_worker_check_ms=0.,check_ms=0.,release_ms=0.,
               combine_ms=0.,answer_checks_ms=0.,outcome='below_threshold',recovered=False)
    wire.metrics(row,'status',wire.minus(b,a))
    require(set(online)==set(range(1,m-d+1)),'Unexpected online set or late worker')
    require(sum(map(len,gaps.values()))==g,'wrong gap count')
    v=None
    if plan is None:
        for sock in online.values():sock.send(['stop'])
        b2=wire.snapshot(ch);b3=b2
    else:
        for j,c in online.items():
            c.send(['check',[[i,cache[i,j]] for i,dest in plan if dest==j]])
        after={j:status(j) for j in online}
        eligible=tuple(j for j in online if not after[j])
        require(len(eligible)>=T,'Insufficient after retry')
        release=digest('release',tau,eligible)
        permit=signed(sk,release)
        t2=ns();b2=wire.snapshot(ch)
        for j,c in online.items():
            c.send([eligible,permit] if j in eligible else ['stop'])
        records={j:ch[j].recv() for j in eligible}
        t3=ns();b3=wire.snapshot(ch)
        Csum=[P.gsum(C[i][h] for i in S) for h in range(T)]
        checked={}
        for j,(raw,sig) in records.items():
            value=P.scalar_read(raw)
            require(valid(pk[j],sig,'answer',release,j,value) and P.check_share(Csum,j,value),'unverified answer')
            checked[j]=value
        t4=ns()
        require(len(checked)>=T,'below T')
        v=P.interpolate(checked)
        require(P.eq(P.com(v),Csum[0]),'aggregate commitment')
        row.update(responders=len(eligible),verified_answers=len(checked),outcome='confirmed',recovered=True,
              check_ms=(t2-t1)/1e6,release_ms=(t3-t2)/1e6,answer_checks_ms=(t4-t3)/1e6,combine_ms=ms(t4))
    stop=ns()
    row.update(recovery_ms=(stop-t0)/1e6,server_cpu_ms=(cpu()-c0)/1e6)
    wire.metrics(row,'check',wire.minus(b2,b))
    wire.metrics(row,'release',wire.minus(b3,b2))
    wire.metrics(row,'recovery',wire.minus(b3,a))
    if plan is not None:
        for j in eligible:ch[j].send(['stats'])
        stats=[ch[j].recv() for j in eligible]
        row.update(cache_check_wall_ms=sum(s[0] for s in stats),cache_check_cpu_ms=sum(s[1] for s in stats),
                   max_worker_check_ms=max(s[0] for s in stats))
    return v

def finish_full(fx,S,pkgs,keys,A,V,vec,gt,row,regid,tau,sk,*,sum_backend="py_ecc",capture=None,pairing_workers=1):
    # Authorized aggregate only, using the pinned backend's normal decrypt/validation APIs.
    t=ns()
    weights={i:fx['w'][i-1] for i in S}
    total=sum(weights.values())
    Dsum=tuple(P.gsum(pkgs[i][0][4][h] for i in S) for h in range(2))
    dk=tuple(P.sub(d,m) for d,m in zip(Dsum,P.mask(vec,V)))
    row['synthesis_ms']=ms(t)
    t=ns()
    for b in range(2):
        require(P.pairing_diff(P.gsum(P.mul(keys[i][b],weights[i]) for i in S),A[b],dk)==gt.one(),'aggregate key check')
    row['key_check_ms']=ms(t)
    # Decode just the authorized sum, with the unmodified range and routine from protocol.py.
    t=ns()
    read=P.make_table(P.L*total,P.H*total,gt)
    uploads={i:pkgs[i][0][3][0] for i in S}
    sums,costs=ciphertext_sum.weighted_sum(uploads,weights,fx['dim'],sum_backend,P,bp)
    u=pkgs['bases']
    out=[]
    pairing_ns=0
    if pairing_workers==1:
        for k,agg in enumerate(sums):
            begin=ns()
            value=P.pairing_diff(agg,u[k],dk)
            pairing_ns+=ns()-begin
            out.append(read(value))
    else:
        begin=ns()
        values=ciphertext_sum.pair_authorized_sum(sums,u,dk,pairing_workers,P)
        pairing_ns=ns()-begin
        out.extend(map(read,values))
    row['decryption_ms']=ms(t)
    row.update(costs, pairing_ms=pairing_ns/1e6,
               remaining_open_ms=row['decryption_ms']-costs['ct_sum_ms']-pairing_ns/1e6)
    if capture is not None:
        capture.append((uploads,weights,sums))
    # Public test vectors are used for an independent correctness check only.
    expected=[sum(weights[i]*fx['q'][i-1][k] for i in S) for k in range(fx['dim'])]
    max_abs=max(abs(x-y) for x,y in zip(out,expected,strict=True))
    require(max_abs==0,'weighted sum mismatch')
    record=('measurement',regid,tau,S,total,tuple(out))
    receipt=signed(sk,*record)
    require(valid(sk.public_key(),receipt,*record),'receipt')
    row.update(verified_rows=2,coordinates_checked=fx['dim'],max_abs_error=max_abs,
               accepted_weight=total,ct_per_client_B=len(pkgs[S[0]][0][3][0]),
               proof_per_client_B=len(pkgs[S[0]][0][3][1]))
    return out

def trial(listener,ctx,pipes,regid,sk,pk,gt,ds,case,full,iteration,order,timeout,verifier,training=None,admission=None,*,record_abort=False,sum_backend="py_ecc",compare_sum=False,pairing_workers=1):
    U=P.U
    ciphertext_sum.check_workers(pairing_workers,P)
    if compare_sum:
        require(full and training is None and case=='all5', 'Sum replay needs a complete all5 fixture')
    capture=[] if compare_sum else None
    f=FIX[ds] if training is None else training.fixture
    P.DIM=f['dim'];P.SCALE=f['scale']
    m,n_off,n_gap,silent=case_parameters(case,len(U))
    row=dict(mode='end_to_end' if full else 'recovery_only',dataset=ds,dim=P.DIM,case=case,
             iteration=iteration,order=order,selected=m,post_offline=n_off,not_submitted=len(U)-m,
             gap_count=n_gap,cutoff_ms=timeout,disconnect='silent' if silent else ('tcp_close' if n_off else 'none'))
    with ExitStack() as stack:
        ch={}
        tick=ns()
        for pipe in pipes:pipe.send('new')
        for _ in U:
            sock,_addr=listener.accept();stack.callback(sock.close)
            c=wire.Channel(sock,ctx,True)
            i,=c.recv()
            require(i in U and i not in ch,'bad client index')
            ch[i]=c
        row['connect_ms']=ms(tick)
        row['handshake_tls_B']=sum(c.handshake for c in ch.values())
        row['tls_cipher']=ch[1].tls.cipher()[0]
        initial=wire.snapshot(ch);started=ns()
        sid=token_bytes(32)
        if training is not None:
            require(full and m==len(U),'Training requires full uploads')
            training.begin(ch,sid,sk,pk,regid,row)
            row['training_ms']=ms(started)
            wire.metrics(row,'training',wire.minus(wire.snapshot(ch),initial))
        a=wire.snapshot(ch);start=ns()
        compact=training is not None and training.directory=='compact'
        base=policy(regid,sid,ds,f,case,full,compact)
        bsig=signed(sk,'policy',base)
        for i in U:ch[i].send([ds,case,full,sid,base,bsig])
        votes=[ch[i].recv() for i in U]
        for i,(v,sig) in zip(U,votes,strict=True):
            require(v[:2]==[i,f['w'][i-1]] and valid(pk[i],sig,'weight',base,*v),'weight vote')
        require(len(set(v[2] for v,_ in votes))==len(U),'duplicate key')
        config=digest('agreed',base,votes)
        cert=signed(sk,'round-0',config)
        for i in U:ch[i].send([votes,cert])
        A=compute_a(config)
        uploaded=[ch[i].recv() for i in U]
        if compact:
            directory_data,views=manifest.distribute(U,uploaded)
        else:
            directory_data=[a[0] for a in uploaded]
            views={j:directory_data for j in U}
        regs,man,stamps,keys,C,gamma=declare(directory_data,config,pk,compact)
        cache={(i,j):data for i,(_,packets) in zip(U,uploaded) for j,data in packets}
        require(len(cache)==len(U)*(len(U)-1),'cache size')
        if not compact:
            require(all(len(cache[i,j])==188 and digest(cache[i,j])==key
                        for i in U for j,key in man[i]),'cache index')
        ready=signed(sk,'round-1',gamma)
        withheld=set() if case in CACHE_LOSS else {(m,j) for j in range(1,n_gap+1)}
        deliveries={j:[[i,cache[i,j]] for i in U if i!=j and (i,j) not in withheld] for j in U}
        for j in U:
            ch[j].send([views[j],ready,deliveries[j]])
        for i in U:
            label,ack=ch[i].recv()
            require(label=='ready' and valid(pk[i],ack,'accepted-cache',gamma,i),'cache ready')
        row['preparation_ms']=ms(start)
        b=wire.snapshot(ch);wire.metrics(row,'preparation',wire.minus(b,a))
        roster=tuple(range(1,m+1))
        V=None
        def prepare(i,packet):
            nonlocal V
            if V is None:
                V=compute_v(gamma)
            pkg=authenticate_upload(packet,i,gamma,A,keys,C,V,f['w'][i-1],pk)
            return pkg,(public(P.DIM,regid,sid,gamma,i,A,keys[i]),*pkg[0][3])

        if admission is not None:
            require(full and training is not None,'Scheduled admission requires live training')
            pkgs,tick=admit(ch,roster,verifier,prepare,admission,row)
        else:
            tick=ns()
            for i in roster:ch[i].send(['upload'])
            packets={i:ch[i].recv() for i in roster}
            row['upload_ms']=ms(tick)
            if training is not None:
                costs=[int.from_bytes(v[1],'big')/1e6 for v in packets.values()]
                row.update(client_crypto_median_ms=median(costs),client_crypto_max_ms=max(costs))
                packets={i:v[0] for i,v in packets.items()}
            tick=ns();pkgs={}
            if full:
                jobs=[]
                for i,packet in packets.items():
                    pkgs[i],job=prepare(i,packet)
                    jobs.append(job)
                proofs=verifier.check(jobs)
                require(proofs.accepted==roster,'Block proof validation')
                row.update(proofs.metrics())
            else:
                for i,packet in packets.items():
                    require(valid(pk[i],packet[0],'recovery-only',gamma,i),'recovery fixture')
                    pkgs[i]=packet
        if full:
            pkgs['bases']=public(P.DIM,regid,sid,gamma,1,A,keys[1]).bases(range(P.DIM))
        S=roster
        require(len(S)>=max(T,P.F+2),'upload quorum')
        weights=tuple(f['w'][i-1] if i in S else 0 for i in U)
        ids=[(i,digest(pkgs[i])) for i in S]
        tau=digest('freeze',gamma,S,weights,sum(weights),ids)
        sig=signed(sk,'freeze',tau)
        for i in S:ch[i].send([tau,sig,S,ids])
        for i in S:
            ack,=ch[i].recv()
            require(valid(pk[i],ack,'ack',tau,i),'freeze acknowledgement')
        row['verification_and_freeze_ms']=ms(tick)
        if admission is not None:
            row['admission_ms']=row['upload_ms']+row['verification_and_freeze_ms']
        wire.metrics(row,'submission',wire.minus(wire.snapshot(ch),b))
        vec=recover(ch,case,S,tau,pk,sk,C,cache,timeout,row)
        if full and vec is not None:
            aggregate=finish_full(f,S,pkgs,keys,A,V,vec,gt,row,regid,tau,sk,
                                  sum_backend=sum_backend,capture=capture,pairing_workers=pairing_workers)
        require((vec is not None)==(m-n_off>=T),'wrong decision')
        row['session_ms']=ms(start)
        row['measured_phases_tls_B']=sum(row[k+'_tls_B'] for k in ('preparation','submission','recovery'))
        row['session_tag']=digest('audit',sid).hex()[:24]
        if full:
            row['sum_backend']=sum_backend
            if pairing_workers>1:
                row['pairing_workers']=pairing_workers
            if vec is None:
                row.update(dict.fromkeys(ciphertext_sum.STAGES,''))
        if compare_sum:
            # Replay only authenticated ciphertexts after the timed session. No keys enter the replay.
            (uploads,weights,expected),=capture
            other='pyblst' if sum_backend=='py_ecc' else 'py_ecc'
            points,costs=ciphertext_sum.weighted_sum(uploads,weights,f['dim'],other,P,bp)
            require(all(P.eq(x,y) for x,y in zip(expected,points,strict=True)), 'Ciphertext sum mismatch')
            row.update(replay_backend=other,matched_points=len(points),
                       **{'replay_'+key:value for key,value in costs.items()})
        if training is not None:
            # Only independent benchmark attempts may record a threshold stop.
            # A normal training run must still terminate without a recovered sum.
            require(vec is not None or (record_abort and m-n_off<T and row['outcome']=='below_threshold'),
                    'Training cannot commit without recovery')
            row['round_ms']=ms(started)
            wire.metrics(row,'round',wire.minus(wire.snapshot(ch),initial))
            if vec is not None:
                training.commit(aggregate,row)
            else:
                row.update(before_model=f['model_hash'])
            # Only serialized lengths leave this process. Compute after the timed interval.
            def size(value):
                return len(msgpack.packb(value,use_bin_type=True))
            row.update(directory=training.directory,
                       directory_up_app_B=sum(size(item) for item,_ in uploaded),
                       directory_down_app_B=sum(map(size,views.values())),
                       packets_up_app_B=sum(size(packets) for _,packets in uploaded),
                       packets_down_app_B=sum(map(size,deliveries.values())),
                       manifest_up_app_B=0 if compact else sum(size(item[2]) for item,_ in uploaded),
                       manifest_down_app_B=sum(size(item[2]) for view in views.values() for item in view))
        return row

def run(args):
    count=getattr(args,'verify_workers',1)
    if count!=1 and not args.full:
        raise ValueError('Parallel proof verification requires a full encrypted session')
    pairing_workers=getattr(args,'pairing_workers',1)
    ciphertext_sum.check_workers(pairing_workers,P)
    if not args.full and pairing_workers!=1:
        raise ValueError('Parallel pairing requires a full encrypted session')
    aggregation=getattr(args,'sum_backend','py_ecc')
    if aggregation!='py_ecc' and not args.full:
        raise ValueError('Ciphertext aggregation requires a full encrypted session')
    ciphertext_sum.select(aggregation,bp)
    name=getattr(args,'proof_backend','py_ecc')
    if name!='py_ecc' and not args.full:
        raise ValueError('Proof acceleration requires a full encrypted session')
    with verification_pool(proof_engine(name),count) as verifier:
        _run(args,verifier)


def _run(args,verifier):
    folder=args.out
    if args.timeout_ms<50 or args.repeat<1:raise ValueError('Invalid test budget')
    folder.mkdir(parents=True,exist_ok=False)
    rng=random.Random(args.order_seed)
    seq=[]
    for r in range(1-args.warmup,args.repeat+1):
        items=[(d,k) for d in (args.datasets[:1] if r<=0 else args.datasets) for k in args.cases]
        rng.shuffle(items)
        seq.extend((d,k,r) for d,k in items)
    with transport(len(seq),proof_backend=getattr(args,'proof_backend','py_ecc')) as network:
        cfg=dict(vars(args),source_revision=REV,platform=platform.platform(),python=sys.version,
            cpu_count=os.cpu_count(),cryptography=cryptography.__version__,msgpack=msgpack.__version__,
            py_ecc=py_ecc.__version__,ssl=ssl.OPENSSL_VERSION,processes=6,transport='TLS1.3/TCP/127.0.0.1',
            threshold=T,quorum=max(T,P.F+2),cases_definition=CASES,
            fixture_sha256=__import__('hashlib').sha256((CONFIGS/'fixtures.json').read_bytes()).hexdigest())
        # The six participant processes are distinct from the server's optional pool.
        pairing_workers=getattr(args,'pairing_workers',1)
        cfg.update(verify_workers=verifier.workers,
                   max_processes=6+(verifier.workers if verifier.workers>1 else 0)
                   +(pairing_workers if pairing_workers>1 else 0))
        (folder/'config.json').write_text(json.dumps(cfg,default=str,indent=2)+'\n')
        with (folder/'raw.csv').open('w',newline='') as out:
            writer=None
            for order,(d,k,r) in enumerate(seq,1):
                row=trial(*network,d,k,args.full,r,order,args.timeout_ms,verifier,
                          sum_backend=getattr(args,'sum_backend','py_ecc'),pairing_workers=pairing_workers)
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=sorted(set(row)|set(['synthesis_ms','key_check_ms','decryption_ms','verified_rows','coordinates_checked','max_abs_error','accepted_weight','ct_per_client_B','proof_per_client_B'])))
                    writer.writeheader()
                writer.writerow(row);out.flush()
                print(order,len(seq),d,k,r,row['outcome'],round(row['recovery_ms'],2),row['recovery_tls_B'],round(row['session_ms']/1000,2),flush=True)
    (folder/'finished.txt').write_text('Complete\n')


@contextmanager
def transport(count, trainers=None, *, proof_backend="py_ecc"):
    """One server roster per process, with a fresh process and TLS endpoint for each client."""
    # The pinned protocol stores its active roster and quantization settings globally.
    if not _ROSTER_LOCK.acquire(blocking=False):
        raise RuntimeError('Run simultaneous TLS experiments in separate processes')
    previous=P.U,P.DIM,P.SCALE
    try:
        if trainers is not None:
            require(len(trainers) in (5,10,20),'Unsupported training roster')
            P.U=tuple(range(1,len(trainers)+1))
        with _network(count,trainers,proof_backend) as network:
            yield network
    finally:
        P.U,P.DIM,P.SCALE=previous
        _ROSTER_LOCK.release()


@contextmanager
def _network(count,trainers,proof_backend):
    U=P.U
    system,gt=P.setup_system()
    sk=Ed25519PrivateKey.generate()
    with tempfile.TemporaryDirectory() as td, socket.socket(socket.AF_INET,socket.SOCK_STREAM) as ls:
        ls.bind(('127.0.0.1',0));ls.listen(max(12,2*len(U)));ls.settimeout(300)
        ctx,pem=wire.contexts(td)
        workers=[];pipes=[]
        sp=mp.get_context('spawn')
        try:
            for i in U:
                pipe,other=sp.Pipe()
                task=sp.Process(target=worker,args=(i,ls.getsockname()[1],pem,other,count,U,None if trainers is None else trainers[i-1],proof_backend),name='client-'+str(i))
                task.start();other.close()
                workers.append(task);pipes.append(pipe)
            names=[sk.public_key().public_bytes_raw()];ids=[os.getpid()]
            for c in pipes:
                if not c.poll(300):raise TimeoutError('worker start')
                name,pid=c.recv();names.append(name);ids.append(pid)
            require(len(set(names))==len(set(ids))==len(U)+1,'workers')
            pk=pubs(names);regid=directory(system,names)
            for c in pipes:c.send(names)
            yield ls,ctx,pipes,regid,sk,pk,gt
            for task in workers:
                task.join(90)
                require(task.exitcode==0,'worker failed')
        finally:
            for task in workers:
                if task.is_alive():task.terminate()
                task.join(5)
            for conn in pipes:conn.close()
