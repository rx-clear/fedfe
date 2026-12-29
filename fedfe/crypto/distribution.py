"""Optional signed Merkle directories and a public, pre-agreed holder schedule.

This is a functional research benchmark, not a production committee election.
"""
from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest

import msgpack

from fedfe.crypto.cost_meter import enc1,enc2,framed

VARIANTS = ('tree','holders','both')


def encode(v):
    return msgpack.packb(v,use_bin_type=True)


def leaf(reg,sender,recipient,packet):
    return sha256(b'\x00'+encode(['FedFE-share-v1',reg,sender,recipient,packet])).digest()


def parent(left,right):
    return sha256(b'\x01'+left+right).digest()


def split(count):
    """Largest power of two strictly below count, per RFC 9162 section 2.1."""
    if type(count) is not int or count<2:
        raise ValueError('No split for this tree')
    return 1<<((count-1).bit_length()-1)


def tree(nodes):
    """Return a root and ordered bottom-up inclusion paths, with no padding."""
    if not nodes:
        raise ValueError('Empty directory')
    if len(nodes)==1:
        return nodes[0],[()]
    k=split(len(nodes))
    left,a=tree(nodes[:k])
    right,b=tree(nodes[k:])
    return parent(left,right),[p+(right,) for p in a]+[p+(left,) for p in b]


def included(node,index,count,path,root):
    if (type(index) is not int or type(count) is not int or not 0<=index<count
            or not isinstance(path,(tuple,list)) or type(root) is not bytes or len(root)!=32
            or type(node) is not bytes or len(node)!=32):
        return False
    sides=[]
    while count>1:
        k=split(count)
        right=index>=k
        sides.append(right)
        if right:
            index-=k
            count-=k
        else:
            count=k
    if len(path)!=len(sides):
        return False
    for adjacent,right in zip(path,reversed(sides)):
        if type(adjacent) is not bytes or len(adjacent)!=32:
            return False
        node=parent(adjacent,node) if right else parent(node,adjacent)
    return compare_digest(node,root)


@dataclass(frozen=True)
class Distribution:
    mode: str
    label: tuple

    def __post_init__(self):
        if self.mode not in VARIANTS:
            raise ValueError('Unknown distribution mode')

    @property
    def compact(self):
        return self.mode in ('tree','both')

    def holders(self,roster,round_no,attempt):
        if len(roster)<3 or len(set(roster))!=len(roster):
            raise ValueError('Invalid holder roster')
        if self.mode=='tree':
            return tuple(roster)
        # Reproducible simulation only. No private inputs, reports, or checks.
        def rank(i):
            return sha256(encode(['FedFE-rotation-v1',self.label,round_no,attempt,roster,i])).digest()
        chosen=set(sorted(roster,key=rank)[:5])
        return tuple(i for i in roster if i in chosen)

    def directory(self,reg,i,recipients,cache,digest):
        others=tuple(j for j in recipients if j!=i)
        if not self.compact:
            return [(j,digest(cache[i,j])) for j in others],{}
        root,paths=tree([leaf(reg,i,j,cache[i,j]) for j in others])
        return root,{(i,j):p for j,p in zip(others,paths,strict=True)}

    def accepts(self,reg,i,j,recipients,packet,manifest,paths,digest):
        if i==j or j not in recipients:
            return False
        if not self.compact:
            return dict(manifest).get(j)==digest(packet)
        others=tuple(h for h in recipients if h!=i)
        return included(leaf(reg,i,j,packet),others.index(j),len(others),paths.get((i,j)),manifest)

    def sizes(self,holders,paths,votes,keys,commitments,manifest,stamps,cache,packages,cert,ready):
        ids=tuple(packages)
        if set(cache)!={(i,j) for i in ids for j in holders if i!=j}:
            raise ValueError('Wrong sealed packet count')
        if set(paths)!=(set(cache) if self.compact else set()):
            raise ValueError('Missing or extra paths')
        dirs,deposits,payloads=[],[],[]
        for i in ids:
            entry=[list(map(enc1,keys[i])),list(map(enc1,commitments[i])),manifest[i],stamps[i]]
            dirs.append(entry)
            deposits.append([entry,[[j,cache[i,j]] for j in holders if j!=i]])
            body,signature=packages[i]
            _,_,sender,ctproof,partial,pi=body
            if sender!=i:
                raise ValueError('Wrong sender')
            nums=[int(v).to_bytes(32,'big') for v in (pi[0],*pi[1])]
            payloads.append([ctproof,list(map(enc2,partial)),nums,signature])
        def incoming(j):
            if j not in holders:
                return []
            return [[i,cache[i,j]]+([paths[i,j]] if self.compact else []) for i in ids if i!=j]
        return dict(ct_B=sum(len(pkg[0][0]) for pkg in payloads),
                    proof_B=sum(len(pkg[0][1]) for pkg in payloads),
                    sealed_share_B=sum(map(len,cache.values())),
                    vote_up_B=sum(map(framed,votes)),deposit_up_B=sum(map(framed,deposits)),
                    upload_up_B=sum(map(framed,payloads)),vote_down_B=len(ids)*framed([votes,cert]),
                    deposit_down_B=sum(framed([dirs,ready,incoming(j)]) for j in ids),
                    paths_B=sum(len(path)*32 for path in paths.values()),
                    hash_down_B=32*len(ids)*(len(ids) if self.compact else len(cache)),
                    packet_count=len(cache),holders=list(holders))
