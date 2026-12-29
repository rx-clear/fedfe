"""Recalculate the main paper totals from the accompanying experimental records.
Run with plain Python 3 (without -O). This script does not train or encrypt.
"""
import csv
from pathlib import Path
from statistics import median

if not __debug__:
    raise SystemExit("Run without optimization so that check assertions are active.")

def read(name):
    with (Path(__file__).resolve().parent / "data" / (name + ".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def total(rows,key):
    return sum(int(r[key]) for r in rows)

rounds=read("rounds")
indices=set()
for policy in ("original","reviewed"):
    rows=[r for r in rounds if r["case"]==policy]
    keys={(r["dataset"],r["seed"],r["step"]) for r in rows}
    assert len(keys)==len(rows)==4410 and (not indices or indices==keys)
    indices=keys
    failures=sum(r["final"]!=r["oracle"] for r in rows)
    assert failures==(515 if policy=="original" else 0)
    retries=sum(int(r["extra_uploads"])>0 for r in rows)
    assert retries==(0 if policy=="original" else 504)
    assert total(rows,"extra_uploads")==4*retries
    print(policy,len(rows),"affected rounds,",failures,"scale differences,",retries,"retries")
print("Paired round-50 validation changes, percentage points")
for row in read("paired"):
    if row["metric"]=="accuracy_4_pct":
        assert abs(float(row["new_pct"])-float(row["old_pct"])-float(row["delta_pp"])) < 1e-9
        print(row["dataset"],[round(float(row[k]),2) for k in ("delta_pp","low95_pp","high95_pp")])

control=[r for r in read("submissions") if r["case"]=="within_flip"]
assert total(control,"changed")==4363 and total(control,"rejected")==0
attempts=read("attempts")
assert len(attempts)==7 and sum(r["action"]=="release" for r in attempts)==3
assert total(attempts,"coordinates")==48
assert all(not r["responders"] for r in attempts if r["action"]!="release")
assert sum(r["action"]=="abort" for r in attempts)==1
print("Encrypted control-flow tests:",len(attempts),"attempts, 3 releases, 1 abort")
dimension=read("dimension")
assert total(dimension,"n")==135
for r in dimension:
    d,g=int(r["d"]),int(r["blocks"])
    assert g==(d+int(r["width"])-1)//int(r["width"])
    proof={"coord":1216*d,"linear":1120*d+96*g,"joint":928*d+96*g}[r["mode"]]
    assert int(r["proof_B"])==proof and int(r["combined_B"])==proof+48*d
print("Proof layouts: all 135 measurements covered by length formulas")

sessions=read("delivery")
assert len(sessions)==40 and total(sessions,"n")==920
assert total(sessions,"accepted")==880 and total(sessions,"matched_coordinates")==640
assert all(int(r["key_rows"])==2 and int(r["attempts"])==1 for r in sessions)
for r in sessions:
    assert sum(int(r[k]) for k in ("vote_up_B","deposit_up_B","upload_up_B","vote_down_B","deposit_down_B"))==int(r["selected_B"])
    assert int(r["share_packets"])==(int(r["n"])-1)*int(r["holders"])
print("Encrypted share delivery: 40 sessions, 880 accepted updates, 640 matching coordinates")
for n,reported in zip([5,10,20,30,50],[1.83,16.25,39.94,55.06,71.39]):
    rows=[r for r in sessions if int(r["n"])==n]
    pairs=[]
    for task in sorted({r["dataset"] for r in rows}):
        modes={r["mode"]:r for r in rows if r["dataset"]==task}
        assert len({r["input_digest"] for r in modes.values()})==1
        pairs.append((modes["original"],modes["both"]))
    assert len(pairs)==3
    diff=median(100*(1-int(v["selected_B"])/int(u["selected_B"])) for u,v in pairs)
    assert round(diff,2)==reported
    print(n,"candidates, paired median byte reduction =",f"{diff:.2f}%")
    if n==50:
        assert all(int(a["responses"])==49 and int(b["responses"])==5 for a,b in pairs)
        times=median(100*(1-float(v["online_s"])/float(u["online_s"])) for u,v in pairs)
        assert round(times,2)==16.80
print("All summary checks passed.")

# New controls for the security analysis and paired encoding study.
from statistics import mean
import json
originals={(r["dataset"],r["seed"],r["step"]):r for r in rounds if r["case"]=="reviewed"}
controls=read("fixed_replay")
assert len(controls)==4410
diffs=[]
for r in controls:
    key=r["dataset"],r["seed"],r["step"]
    a=originals.pop(key)
    best=max(s for s in (64,128,256,512) if r["fit_"+str(s)]=="1")
    assert str(best)==r['reviewed']==a["final"]==a["oracle"]
    for s in (64,128,256,512):
        assert int(r[f'fit_{s}'])==int(s<=best)
    for phase in ("provisional","final"):
        assert abs(float(a["mae_"+phase])-float(r["local_mae_"+a[phase]]))<1e-11
    x,y,z=(float(r["aggregate_mae_"+u]) for u in ("128",a["provisional"],a["final"]))
    diffs.append((r["dataset"],x,y,z,int(a["extra_uploads"])))
assert not originals
assert [len(controls)-total(controls,f"fit_{s}") for s in [64,128,256,512]]==[0,0,88,739]
print("Weighted aggregate MAE on matching inputs: fixed 128, initial, reviewed")
for task in ("BreastMNIST","PneumoniaMNIST","VesselMNIST3D","all"):
    subset=[row for row in diffs if task=="all" or row[0]==task]
    vals=[mean(row[i] for row in subset) for i in (1,2,3)]
    print(task, *(f"{a:.9f}" for a in vals))
    if task=="all":
        print(f"Aggregate MAE reduction = {100*(1-vals[2]/vals[1]):.2f}%")
        assert [round(v,6) for v in vals]==[0.001079,0.000402,0.000352]
        assert round(100*(1-vals[2]/vals[1]),2)==12.51
retry=[row for row in diffs if row[4]>0]
assert len(retry)==504 and sum(r[2]>r[3] for r in retry)==501
assert [r[0] for r in retry if r[2]<r[3]]==["PneumoniaMNIST"]*3
assert all(r[2]==r[3] for r in diffs if r[4]==0)
for a in attempts:
    ids=lambda k: tuple(map(int,a[k].split()))
    if int(a['attempt'])==2:
        prior=next(r for r in attempts if r['fixture']==a['fixture'] and int(r['attempt'])==1)
        assert prior['evidence']==a['previous'] and prior['session']!=a['session']
        assert prior['accepted']==a['roster'] and prior['action']=='retry'
        assert (int(a['ciphertext_proof_bytes']),int(a['sealed_share_bytes']))==(62848,2256)
    if a['action']=='release':
        assert set(ids('responders')).issubset(ids('accepted'))
        assert int(a['mass'])==sum(ids('weights')[i-1] for i in ids('accepted'))
        assert int(a['verified_rows'])==2
    else:
        assert not a['receipt'] and int(a['coordinates'])==0
gate=json.loads((Path(__file__).resolve().parent/'data'/'gate.json').read_text())
for n,count in [(5,61419),(6,763423)]:
    g=gate[str(n)]
    assert g["report_vectors"]==5**n and g["terminal_paths"]==count
    assert g["authorized"]+g["stopped"]==count and g["mismatches"]==0
assert gate['6']['changed_roster_still_at_least_four']==8280
print("Matched-input checks, recorded gate counts and attempt checks passed.")
print("Use python -m fedfe audit-paper --gate to repeat the enumeration.")
for group,keys,session_count in [
    ("attempt_coordinates",("fixture",),3),
    ("delivery_coordinates",("dataset","n","trial","mode"),40)
]:
    keyed={}
    for r in read(group):
        key=tuple(r[k] for k in keys)
        col=int(r["coordinate"])
        assert col not in keyed.setdefault(key,set())
        keyed[key].add(col)
        assert int(r["reference"])==int(r["decrypted"])
    assert len(keyed)==session_count
    assert all(cols==set(range(1,17)) for cols in keyed.values())
    print(group,session_count*16,"coordinates verified against logged references.")
