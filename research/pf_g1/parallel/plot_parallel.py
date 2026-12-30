"""Produce a two-panel vector figure directly from the audited measurements."""
from pathlib import Path
import csv
import math
import argparse

LABELS=("Serial","Clients only","Server only","Both")
ZH=("全串行","仅客户端","仅服务端","两端并行")
COLORS=("#5b7185","#4284ac","#4284ac","#00786d")


def chart(root,zh=False):
    with (root/"summary.csv").open(encoding="utf8",newline="") as fh:
        rows=list(csv.DictReader(fh))
    labels=ZH if zh else LABELS
    pieces=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 360" width="1120" height="360">',
            '<title>PF-G1 proof scheduling: median aggregation latency and observed range</title>',
            '<rect width="1120" height="360" fill="#ffffff"/>',
            '<g font-family="DejaVu Sans, Noto Sans CJK SC, sans-serif">']
    def txt(x,y,t,size=19,color="#162e46",weight=400,align="start"):
        pieces.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{align}" fill="{color}">{t}</text>')
    def rule(x1,y1,x2,y2,c="#dce4ea",width=1.3):
        pieces.append(f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{c}" stroke-width="{width}"/>')
    for j,d in enumerate((16,160)):
        group=[r for r in rows if int(r["dim"])==d]
        assert [r["schedule"] for r in group]==["serial","clients","server","both"]
        left=14+j*565
        x0=left+137
        # Round each scale to four easy intervals, using seconds on both axes.
        peak=max(float(r["high_ms"]) for r in group)/1000
        step=next(x for x in (.125,.25,.5,.75,1,1.5,2,2.5,3,4,5,7.5,10,15,20,25,50,100) if 4*x>=peak)
        scale=315/(4*step)
        txt(left,28,f"{d} 维  ·  秒" if zh else f"{d} coordinates  /  seconds",22,weight=700)
        for tick in range(5):
            xx=x0+tick*step*scale
            rule(xx,50,xx,267)
            txt(xx,293,f"{tick*step:g}",17,"#526a7e",400,"middle")
        for i,r in enumerate(group):
            y=76+i*54
            v,lo,hi=[float(r[k])/1000 for k in ("median_ms","low_ms","high_ms")]
            txt(left,y+6,labels[i],18,weight=600 if i==3 else 400)
            pieces.append(f'<rect x="{x0}" y="{y-13}" width="{v*scale}" height="26" fill="{COLORS[i]}"/>')
            l=x0+lo*scale
            h=x0+hi*scale
            for a,b,c,e in ((l,y,h,y),(l,y-7,l,y+7),(h,y-7,h,y+7)):
                rule(a,b,c,e,"#152f46",2.5)
            txt(left+518,y+6,f"{v:.2f}",19,weight=700,align="end")
    rule(554,12,554,301)
    rule(14,310,1100,310)
    txt(14,342,"柱长为中位数，横线为最小值至最大值。每组 6 场。两图横轴刻度不同。" if zh else
        "Bars show medians. Whiskers span min to max. Six observations per setting. Axes differ.",18,"#465f75")
    return "".join(pieces+["</g></svg>"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path,nargs="?",default=Path(__file__).parent/"results")
    root=parser.parse_args().root
    for lang in ("en","zh"):
        (root/f"latency-{lang}.svg").write_text(chart(root,lang=="zh"),encoding="utf8")
