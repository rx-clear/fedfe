"""Independent byte accounting and normal-case tests. No external network."""
import socket,tempfile,unittest,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fedfe.recovery import wire
from fedfe.analysis.analyse import percentile
from fedfe.paths import CONFIGS
class WireTests(unittest.TestCase):
    def test_both_ends(self):
        with tempfile.TemporaryDirectory() as td, socket.socket() as ls:
            ctx,pem=wire.contexts(td)
            self.assertEqual(list(Path(td).iterdir()),[])
            ls.bind(('127.0.0.1',0));ls.listen()
            def peer():
                with socket.create_connection(ls.getsockname(),timeout=10) as s:
                    c=wire.Channel(s,wire.client_context(pem),False)
                    start=wire.snapshot({0:c})
                    for length in (1,188,230,14944,156160):
                        msg=c.recv()
                        self.assertEqual(msg,[length,b'K'*length])
                        c.send(hashlib.sha256(msg[1]).digest())
                    return wire.minus(wire.snapshot({0:c}),start)
            with ThreadPoolExecutor(1) as pool:
                runner=pool.submit(peer)
                s,_=ls.accept()
                with s:
                    ch=wire.Channel(s,ctx,True)
                    start=wire.snapshot({0:ch})
                    for length in (1,188,230,14944,156160):
                        ch.send([length,b'K'*length])
                        self.assertEqual(ch.recv(),hashlib.sha256(b'K'*length).digest())
                    server=wire.minus(wire.snapshot({0:ch}),start)
                    client=runner.result()
                    self.assertEqual(server,tuple(client[i] for i in [1,0,3,2,5,4]))
                    self.assertEqual(server[1]-server[3],5*22)
                    self.assertGreater(server[0]-server[2],5*22)
    def test_inputs(self):
        f=json.loads((CONFIGS/'fixtures.json').read_text())
        self.assertEqual(len(f),6)
        self.assertEqual({k['dim'] for k in f.values()},{16,160})
        for ds in f.values():
            self.assertEqual(len(ds['w']),5);self.assertEqual(len(ds['q']),5)
            self.assertTrue(min(ds['w'])>0)
            for row in ds['q']:
                self.assertEqual(len(row),ds['dim'])
                self.assertTrue(all(type(x) is int and -31<=x<=31 for x in row))
    def test_percentile(self):
        self.assertAlmostEqual(percentile([0,1,2,3,4],.95),3.8)
        self.assertAlmostEqual(percentile([3],.95),3)
if __name__=='__main__':unittest.main()
