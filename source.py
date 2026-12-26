"""Use the original, pinned FedFE modules as the only protocol backend."""
from pathlib import Path
import os,sys,hashlib,urllib.request
HERE=Path(__file__).resolve().parent
SRC=Path(os.environ.get('FEDFE_ROOT',HERE/'src')).resolve()
REV='aca08a3214123863c5922bbf8f9728924c8b81e5'
HASHES={'protocol.py':'36a514fd61a92ca7edebba65cd5565a0a24bc585fb82e5d9e0234845c60c8c3d',
        'block_proof.py':'e481b3fc7bae2e606546f5b7631eece7e9ed2865d2e08cf81890ff7b824068af',
        'model.py':'06219074476b10d093f1ed84f6935c562bd569818db001164885168e71b33ebc',
        'output_data.py':'9c88737a6ac7ba76e37e9e1ac67b1d1428e53925576af2562ea4a6ddbeaef040'}
def prepare(download=False):
    if download:SRC.mkdir(exist_ok=True,parents=True)
    for name,expected in HASHES.items():
        f=SRC/name
        if f.is_file():raw=f.read_bytes()
        elif download:
            with urllib.request.urlopen('https://raw.githubusercontent.com/rx-clear/fedfe/'+REV+'/'+name,timeout=90) as reply:
                raw=reply.read(1000000)
        else:raise FileNotFoundError(f'Prepare pinned sources with python source.py or set FEDFE_ROOT. Missing {name}')
        data=raw.replace(b'\r\n',b'\n')
        if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Source mismatch '+name)
        if not f.exists():
            with f.open('xb') as out:out.write(data)
    sys.path.insert(0,str(SRC))
if __name__=='__main__':prepare(True)
