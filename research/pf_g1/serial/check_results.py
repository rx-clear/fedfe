"""Offline cross-check of public CSV records. Only Python's standard library is needed."""
from pathlib import Path
from statistics import median
from hashlib import sha256
from collections import Counter
import csv
import json
import sys

def read(file):
    with file.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

def check(ok, message):
    if not ok:
        raise ValueError(message)

def uniq(rows, keys):
    idx={tuple(r[k] for k in keys):r for r in rows}
    check(len(idx)==len(rows), "duplicate record")
    return idx

def store(path, rows):
    with path.open('w',newline='',encoding='utf8') as h:
        file=csv.DictWriter(h, fieldnames=rows[0].keys())
        file.writeheader()
        file.writerows(rows)

def audit(root):
    packed=root/"packed"
    g1=root/"g1"
    reference=read(packed/"reference/raw.csv")
    base=read(packed/"candidate/raw.csv")
    ctrl=[r for r in base if r["case"]=="Lepcat-packed"]
    dcr=[r for r in base if r["case"]!="Lepcat-packed"]
    check(len(ctrl)==18 and len(dcr)==90, "packed grid")
    check(Counter(r['case'] for r in dcr)=={c:18 for c in ("online","off1","off2","repair","stop")}, "cases")
    check(sum(int(r['coordinates']) for r in dcr)==6336, "packed coordinates")
    key=("dataset","trial")
    ref=uniq(reference,key)
    one=read(g1/"first.csv")
    reps=uniq(one,key)
    check(len(ref)==len(reps)==18 and ref.keys()==reps.keys(), "first-round cases")
    check(sum(int(r["dim"]) for r in one)==1584, "first-round coordinates")
    for k,r in reps.items():
        orig=ref[k]
        check(all(orig[x]==r[x] for x in ("dim","vector_B","proof_B","sum_sha256")), "first-round result")
        check(orig["key_checks"]==r["key_rows"]=="2" and r["max_abs_error"]=="0" and
              orig["accepted"]==r["admitted"]=="1 2 3 4 5","first-round admission")
    for row in dcr+ctrl:
        f=ref[(row['dataset'],row['trial'])]
        if row['case']=="stop":
            check(row["outcome"]=="stop" and row["responses"]=="0" and not row["sum_sha256"], "stop")
        else:
            check(row["outcome"]=="ok" and row["sum_sha256"]==f["sum_sha256"] and
                  row["max_abs_error"]=="0", "packed result")
    coords=0
    trained=read(g1/"training.csv")
    packed_train=[dict(dataset="BreastMNIST",**r) for r in read(packed/"training/raw.csv")]+read(root/"packed_extra.csv")
    outputs=[]
    stats=[]
    for dim in ("16","160"):
        pick=lambda a:[r for r in a if r["dim"]==dim]
        a=pick(reference)
        b=pick(one)
        c=pick([r for r in dcr if r["case"]=="online"])
        check(len(a)==len(b)==len(c)==9,"dimension counts")
        ms=lambda r: float(r["wall_ms"]) if "wall_ms" in r else int(r["wall_ns"])/1e6
        for label,rows in [("FedFE",a),("PF-G1",b),("PF-packed",c)]:
            times=[ms(r) for r in rows]
            stats.append(dict(dim=dim,implementation=label,n=9,median_ms=round(median(times),4),
                min_ms=round(min(times),4),max_ms=round(max(times),4),vector_B=rows[0]["vector_B"],
                proof_B=rows[0].get("proof_B",""),
                prove_and_verify_pct=round(median(100*(float(r["prove_ms"])+float(r["verify_ms"]))/ms(r)
                                                  for r in rows),4) if label=="PF-G1" else "",
                open_ms=round(median(float(r["open_ms"]) for r in rows),4) if label=="PF-G1" else ""))
    trace=uniq(packed_train,("dataset","step"))
    gtrace=uniq(trained,("dataset","step"))
    check(len(gtrace)==len(trace)==150 and trace.keys()==gtrace.keys(), "training keys")
    for ds,n,nv,m in [("BreastMNIST",546,78,57),("PneumoniaMNIST",4708,524,389),("VesselMNIST3D",1335,191,169)]:
        last=None
        for step in range(1,51):
            k=ds,str(step)
            r,b=gtrace[k],trace[k]
            check(all(r[s]==b[s] for s in ("before","after","scale","case","sum_sha256","accuracy","macro_f1",
                                           "mean_site_accuracy","min_site_accuracy")), "trajectory "+ds+str(step))
            check(r["reference"]==r["after"] and (last is None or r["before"]==last),"head")
            check(r["case"]==("online","off1","off2","repair")[(step-1)%4] and
                  r["mass"]==b["weight"]==str(n) and r["max_abs_error"]=="0" and r["key_rows"]=="2","mass")
            check(r["valid"]==b["responses"] and r["resends"]==b["resends"],"recovery")
            coords+=int(r["dim"])
            last=r["after"]
        outputs.append(dict(dataset=ds,seed=101,split="IID",n_train=n,n_val=nv,steps=50,
                            accuracy=r["accuracy"],macro_f1=r["macro_f1"],majority_acc=m/nv,
                            head_matches=50,integer_sum_matches=50))
    check(coords==2400,"training count")
    faults=read(g1/"faults.csv")
    check(len(uniq(faults,("dataset","case")))==24,"fault grid")
    check(Counter(r["outcome"] for r in faults)==dict(ok=12,threshold_stop=3,admission_stop=3,response_stop=3,repair_stop=3),"fault results")
    for r in faults:
        check(r["outcome"]==r["expected"] and (bool(r["sum_sha256"])==(r["outcome"]=="ok")), "fault check")
        if r["outcome"] not in ("ok","response_stop"):
            check(r["sent"]=="0","early reply")
    review=read(g1/"review.csv")
    check([r["action"] for r in review]==["retry","release","retry","release","release","retry","abort"],"review")
    check(sum(int(r["checked_coordinates"]) for r in review)==48,"review sums")
    check(all(r["sent"]=="0" for r in review if r["action"]!="release"),"review response")
    sessions=[r["session"] for r in one+trained+faults+review]
    check(len(set(sessions))==199,"duplicate session ID")
    tags=[r["tag"] for r in dcr+packed_train]
    check(len(set(tags))==240,"duplicate packed tag")
    for name in ("first","training","faults"):
        meta=json.loads((g1/(name+".json")).read_text())
        check(meta["sha256"]==sha256((g1/(name+".csv")).read_bytes()).hexdigest(), "file "+name)
    if (root/"pilot").is_dir():
        for label, rows, keys in [("first",one,key), ("training",trained,("dataset","step"))]:
            old=uniq(read(root/"pilot"/(label+".csv")),keys)
            for k,r in uniq(rows,keys).items():
                check(old[k]["sum_sha256"]==r["sum_sha256"] and old[k].get("after")==r.get("after"),"pilot")
    return stats,outputs

if __name__=="__main__":
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/"results"
    stats,outputs=audit(root)
    if "--export" in sys.argv[2:]:
        store(root/"timings.csv",stats)
        store(root/"metrics.csv",outputs)
    print(json.dumps(dict(status="PASS",timings=stats,validation=outputs), indent=2))
