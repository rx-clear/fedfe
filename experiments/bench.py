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
    ap.add_argument('--proof-backend',choices=('py_ecc','pyblst'),default='py_ecc',
                    help='Select the G1 implementation for full-session range proofs')
    ap.add_argument('--sum-backend',choices=('py_ecc','pyblst'),default='py_ecc',
                    help='Select the G1 implementation for the server ciphertext sum')
    ap.add_argument('--pairing-workers',type=int,choices=range(1,6),default=1,
                    help='Dedicated local server processes for authenticated aggregate pairings')
    ap.add_argument('--verify-workers',type=int,choices=range(1,6),default=1,
                    help='--full 服务端范围证明验证进程数，1 为串行')
    args=ap.parse_args()
    if not args.full and args.verify_workers!=1:
        ap.error('--verify-workers 并行验收仅适用于 --full 加密会话')
    if not args.full and args.proof_backend!='py_ecc':
        ap.error('--proof-backend pyblst requires --full')
    if not args.full and args.sum_backend!='py_ecc':
        ap.error('--sum-backend pyblst requires --full')
    if not args.full and args.pairing_workers!=1:
        ap.error('--pairing-workers requires --full')
    run(args)

if __name__ == "__main__":
    main()
