"""Run one independent prove/verify pair in a new interpreter, returning only metrics."""
import gc
import json
from dataclasses import replace
from pathlib import Path
import sys
import time

from experiments.dim_inputs import fingerprint


def rss():
    """Process high water mark in bytes, including interpreter and imports."""
    if sys.platform=='win32':
        import ctypes as c
        from ctypes import wintypes as w

        class Counters(c.Structure):
            _fields_ = [('cb',w.DWORD),('faults',w.DWORD),('peak',c.c_size_t),
                        ('current',c.c_size_t),('other',c.c_size_t*6)]
        get = c.windll.kernel32.GetCurrentProcess
        get.restype = w.HANDLE
        query = c.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [w.HANDLE,c.POINTER(Counters),w.DWORD]
        rec = Counters()
        rec.cb = c.sizeof(rec)
        if not query(get(),c.byref(rec),rec.cb):
            raise c.WinError()
        return int(rec.peak)
    if sys.platform=='linux':
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1])*1024
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)


def timed(func,*args):
    c = time.process_time_ns()
    t = time.perf_counter_ns()
    obj = func(*args)
    return obj, time.perf_counter_ns()-t, time.process_time_ns()-c


def run(case,mode,width):
    from fedfe.crypto import block_proof as bp
    values = case['values']
    d = case['d']
    warm,key = bp.new_example(1,width,mode)
    if not bp.verify(warm,*bp.prove(warm,key,[0])):
        raise RuntimeError('Warm-up failed')
    del warm,key
    pub,secret = bp.new_example(d,width,mode)
    pub = replace(pub,client=case['client'])
    if pub.width!=width:
        raise ValueError('Noncanonical width')
    gc.collect()
    initial = rss()
    (ct,proof),gen,gcpu = timed(bp.prove,pub,secret,values)
    after = rss()
    valid,ver,vcpu = timed(bp.verify,pub,ct,proof)
    peak = rss()
    if not valid or len(ct)!=48*d or len(proof)!=bp.length(mode,d,width):
        raise RuntimeError('Proof or length check failed')
    return dict(input_sha256=fingerprint(values),scale=case['scale'],blocks=len(list(pub.blocks())),
                ct_B=len(ct),proof_B=len(proof),generate_ns=gen,verify_ns=ver,
                generate_cpu_ns=gcpu,verify_cpu_ns=vcpu,warm_hwm_B=initial,
                after_generate_hwm_B=after,peak_rss_B=peak,verified=int(valid))


if __name__=='__main__':
    print(json.dumps(run(**json.load(sys.stdin))))
