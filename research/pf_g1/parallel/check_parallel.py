"""Standalone audit of archived summaries, with no data download. Python 3.12 standard library."""
from pathlib import Path
import csv
import json
import math
import argparse
from hashlib import sha256
from statistics import median
from collections import Counter

BASE = Path(__file__).resolve().parent
REF = BASE/"reference"
MODES = ("serial","clients","server","both")


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def index(rows,*keys):
    out={tuple(r[k] for k in keys):r for r in rows}
    require(len(out)==len(rows), "duplicate records")
    return out


def equal_subset(a,b,*keys):
    left,right=index(a,*keys), index(b,*keys)
    require(left.keys()==right.keys(),"row index mismatch")
    for k,required in left.items():
        for field,v in required.items():
            require(right[k][field]==v, f"{k} {field}")


def save(out,rows):
    with out.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check_bench(root):
    source=root/"measures"
    ref=json.loads((REF/"first.json").read_text())
    cfg=json.loads((source/"metadata.json").read_text())
    require(cfg["worker_processes"]==10 and cfg["per_role"]==5 and cfg["startup_ms"]>0,"workers")
    for key in ("pf_workers.py","pf_parallel.py","bench_parallel.py"):
        require(sha256((BASE/key).read_bytes()).hexdigest()==cfg["file_sha256"][key], "source changed "+key)
    warm=read(source/"warm.csv")
    raw=read(source/"raw.csv")
    require(len(raw)==48 and len(warm)==2, "experiment size")
    require([r["schedule"] for r in warm]==["both","serial"],"warmup")
    seen=set()
    for r in raw+warm:
        require(r["session"] not in seen, "session repeated")
        seen.add(r["session"])
        g=ref[r["dataset"]]
        require(all(r[k]==str(v) for k,v in g.items()), "reference output")
        require(r["sent"]==r["valid"]=="5" and r["outcome"]=="ok" and r["max_error"]=="0" and
                r["admitted"]=="1 2 3 4 5" and r["key_rows"]=="2", "admission/key")
        d=int(r["dim"])
        require(int(r["vector_B"])==5*d*48 and int(r["proof_B"])==5*(928*d+96*((d+31)//32))
                and int(r["sealed_B"])==20*92,"payload changed")
        parts=[float(r[k+"_ms"]) for k in ("prepare","prove","verify","recover","open")]
        require(min(parts)>0 and sum(parts)<=float(r["wall_ms"])+0.01 and
                float(r["outer_ms"])>=float(r["wall_ms"]) and float(r["cpu_ms"])>0,
                "timing")
        require((r["schedule"]=="serial")== (float(r["worker_task_cpu_ms"])==0),"worker timer")
    records=index(raw,"dataset","trial","schedule")
    pairs=[]
    for ds in sorted(ref):
        for trial in ("1","2"):
            group={m:records[ds,trial,m] for m in MODES}
            require(sorted(r["position"] for r in group.values())==list("1234"), "positions")
            for m,r in group.items():
                require(int(r["position"])+int(records[ds,str(3-int(trial)),m]["position"])==5,"run order")
                t=float(r["wall_ms"])
                base=float(group["serial"]["wall_ms"])
                pairs.append(dict(dataset=ds,dim=int(r["dim"]),trial=trial,schedule=m,
                                  serial_ms=base,wall_ms=t,saved_ms=base-t,speedup=base/t,
                                  reduction_pct=100*(base-t)/base))
    stats=[]
    for d in (16,160):
        for m in MODES:
            group=[r for r in raw if int(r["dim"])==d and r["schedule"]==m]
            paired=[r for r in pairs if r["dim"]==d and r["schedule"]==m]
            require(len(group)==len(paired)==6,"group size")
            med=lambda k:median(float(r[k]) for r in group)
            pair=lambda k:median(r[k] for r in paired)
            save_time=pair("saved_ms")
            stats.append(dict(dim=d,schedule=m,n=6,median_ms=med("wall_ms"),
                              low_ms=min(float(r["wall_ms"]) for r in group),
                              high_ms=max(float(r["wall_ms"]) for r in group),
                              generation_ms=med("prove_ms"),admission_ms=med("verify_ms"),open_ms=med("open_ms"),
                              approx_cpu_ms=median(float(r["cpu_ms"])+float(r["worker_task_cpu_ms"]) for r in group),
                              paired_median_speedup=pair("speedup"),paired_median_reduction_pct=pair("reduction_pct"),
                              paired_median_saved_ms=save_time,faster_pairs=sum(r["saved_ms"]>0 for r in paired),
                              estimated_startup_rounds=math.ceil(cfg["startup_ms"]/save_time)
                              if m=="both" and save_time>0 else ""))
    return dict(status="PASS",rounds=48,coordinates=sum(int(r["dim"]) for r in raw),
                paired_inputs=12,unique_sessions=len(seen),startup_ms=cfg["startup_ms"]),pairs,stats,seen


def check_runs(root,seen):
    rows={}
    for name,keys,n in [("training",("dataset","step"),150),("faults",("dataset","case"),24),
                        ("review",("fixture","attempt"),7)]:
        a=read(REF/(name+".csv"))
        b=read(root/"checks"/(name+".csv"))
        require(len(a)==len(b)==n, "count "+name)
        equal_subset(a,b,*keys)
        for r in b:
            require(r["session"] not in seen and r["schedule"]=="both","session "+name)
            seen.add(r["session"])
        rows[name]=b
    require(all(r["reference"]==r["after"] and r["max_abs_error"]=="0" and r["key_rows"]=="2"
                for r in rows["training"]),"model matches")
    require(Counter(r["outcome"] for r in rows["faults"])=={
        "ok":12,"admission_stop":3,"response_stop":3,"threshold_stop":3,"repair_stop":3},"fault cases")
    require(Counter(r["action"] for r in rows["review"])=={"release":3,"retry":3,"abort":1},"review")
    require(all(r["sent"]=="0" for r in rows["review"] if r["action"]!="release"),"early response")
    cross=read(root/"checks/cross.csv")
    require(len(index(cross,"dataset","client"))==10 and len({r["payload_sha256"] for r in cross})==10,
            "cross proof count")
    require(all(r["serial"]==r["parallel"]==r["expected"] for r in cross)
            and sum(int(r["expected"]) for r in cross)==8,"cross verification")
    return dict(checkpoints=150,training_coordinates=2400,faults=24,fault_outputs=12,
                review_attempts=7,review_releases=3,cross_checked=10,cross_valid=8,cross_invalid=2)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path,nargs="?",default=BASE/"results")
    p.add_argument("--bench-only",action="store_true")
    p.add_argument("--export",action="store_true")
    args=p.parse_args()
    summary,pairs,stats,seen=check_bench(args.root)
    if not args.bench_only:
        summary.update(check_runs(args.root,seen))
    if args.export:
        save(args.root/"summary.csv",stats)
        save(args.root/"paired.csv",pairs)
        (args.root/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    for row in stats:
        print(row["dim"], row["schedule"], round(row["median_ms"],2), "ms",
              round(row["paired_median_speedup"],3),"x",row["faster_pairs"],"/",row["n"])

if __name__=="__main__":
    main()
