"""Incremental benefit of server parallelism with parallel clients, exact same datasets and trial IDs."""
from pathlib import Path
import argparse
from statistics import median
from check_parallel import check_bench, save

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path,nargs="?",default=Path(__file__).parent/"results")
    base=parser.parse_args().root
    _,pairs,_,_=check_bench(base)
    keyed={(r["dataset"],r["trial"],r["schedule"]):r for r in pairs}
    out=[]
    for row in pairs:
        if row["schedule"]!="both":
            continue
        ref=keyed[row["dataset"],row["trial"],"clients"]["wall_ms"]
        t=row["wall_ms"]
        out.append(dict(dataset=row["dataset"],trial=row["trial"],dim=row["dim"],clients_only_ms=ref,
                        both_ms=t,saved_ms=ref-t,speedup=ref/t,reduction_pct=(1-t/ref)*100))
    save(base/"server_increment.csv",out)
    for d in (16,160):
        a=[r for r in out if r["dim"]==d]
        print(d, "median reduction %",round(median(r["reduction_pct"] for r in a),2),
              "faster",sum(r["saved_ms"]>0 for r in a),"of",len(a))

if __name__=="__main__":
    main()
