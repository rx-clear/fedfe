"""TLS 1.3 over IPv4 loopback. Count the bytes actually read/written on the TCP sockets."""
import ssl,socket,struct,msgpack,datetime as dt,os,time
from pathlib import Path
from cryptography import x509
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import ec

def contexts(folder):
    key=ec.generate_private_key(ec.SECP256R1())
    subject=x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME,'localhost')])
    now=dt.datetime.now(dt.timezone.utc)
    cert=(x509.CertificateBuilder().subject_name(subject).issuer_name(subject).public_key(key.public_key())
        .serial_number(x509.random_serial_number()).not_valid_before(now-dt.timedelta(minutes=2))
        .not_valid_after(now+dt.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName('localhost')]),critical=False)
        .add_extension(x509.BasicConstraints(ca=False,path_length=None),critical=True)
        .sign(key,hashes.SHA256()))
    pem=cert.public_bytes(serialization.Encoding.PEM)
    folder=Path(folder)
    c,k=folder/'local.crt',folder/'key.pem'
    c.write_bytes(pem)
    with os.fdopen(os.open(k,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'wb') as out:
        out.write(key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version=ctx.maximum_version=ssl.TLSVersion.TLSv1_3
    ctx.num_tickets=0
    ctx.load_cert_chain(str(c),str(k))
    k.unlink();c.unlink()
    return ctx,pem.decode()

def client_context(pem):
    c=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    c.minimum_version=c.maximum_version=ssl.TLSVersion.TLSv1_3
    c.load_verify_locations(cadata=pem)
    return c

class Channel:
    def __init__(self,sock,ctx,server):
        self.sock=sock
        self.sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        self.sock.settimeout(1800)
        self.ib,self.ob=ssl.MemoryBIO(),ssl.MemoryBIO()
        self.tls=ctx.wrap_bio(self.ib,self.ob,server_side=server,server_hostname=None if server else 'localhost')
        self.tx=self.rx=self.appsend=self.apprecv=self.upframes=self.downframes=0
        self._op(self.tls.do_handshake)
        if self.tls.version()!='TLSv1.3':raise ValueError('TLS 1.3 required')
        self.handshake=self.tx+self.rx
    def flush(self):
        while self.ob.pending:
            data=self.ob.read()
            self.sock.sendall(data)
            self.tx+=len(data)
    def _op(self,f):
        while True:
            try:
                v=f();self.flush();return v
            except ssl.SSLWantReadError:
                self.flush()
                data=self.sock.recv(65536)
                if not data:raise EOFError('peer closed')
                self.rx+=len(data);self.ib.write(data)
    def send(self,obj):
        payload=msgpack.packb(obj,use_bin_type=True)
        frame=struct.pack('!I',len(payload))+payload
        self.appsend+=len(frame);self.downframes+=1
        n=0
        while n<len(frame):
            n+=self._op(lambda:self.tls.write(frame[n:]))
    def _read(self,n):
        result=bytearray()
        while len(result)<n:
            chunk=self._op(lambda:self.tls.read(n-len(result)))
            if not chunk:raise EOFError('peer closed')
            result.extend(chunk)
        return bytes(result)
    def recv(self):
        n,=struct.unpack('!I',self._read(4))
        if n>2_000_000:raise ValueError('Oversized frame')
        frame=self._read(n)
        self.apprecv+=4+n;self.upframes+=1
        return msgpack.unpackb(frame,raw=False,strict_map_key=True)
    def close(self):self.sock.close()

def snapshot(ch):
    return tuple(sum(getattr(x,attr) for x in ch.values()) for attr in ('tx','rx','appsend','apprecv','upframes','downframes'))
def minus(end,start):return tuple(a-b for a,b in zip(end,start))
def metrics(data,prefix,v):
    for name,x in zip(['down_B','up_B','down_app_B','up_app_B','up_frames','down_frames'],v):
        data[prefix+'_'+name]=x
    data[prefix+'_tls_B']=v[0]+v[1]
