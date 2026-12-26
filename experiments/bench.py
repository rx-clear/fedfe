"""Real TLS loopback FedFE recovery benchmark. All keys are ephemeral test material."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
import argparse
from pathlib import Path
from fedfe.recovery.session import CASES, DEFAULT_CASES, FIX, run

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--datasets',nargs='+',choices=list(FIX),default=['BreastMNIST'])
    ap.add_argument('--cases',nargs='+',choices=list(CASES),default=DEFAULT_CASES)
    ap.add_argument('--warmup',type=int,default=0)
    ap.add_argument('--repeat',type=int,default=1)
    ap.add_argument('--timeout-ms',type=int,default=250)
    ap.add_argument('--order-seed',type=int,default=101)
    run(ap.parse_args())

if __name__ == "__main__":
    main()
