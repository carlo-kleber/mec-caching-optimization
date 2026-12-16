"""Reconstruction of second-topology CSV structure, using directed capacities."""
from pilot import *

def topology2():
    g=nx.DiGraph(); rings=['11','12','21','22','31']; routers=[f'anEx{r}-r{i}' for r in rings for i in range(4)]+[f'anIn{i}-c' for i in range(1,4)]
    loc=[f'anEx{r}-r{i}-rrh{j}' for r in rings for i in range(1,4) for j in range(1,7)]
    g.add_nodes_from(routers+loc)
    def edge(u,v,r):
        g.add_edge(u,v,rate=r);g.add_edge(v,u,rate=r)
    for a in loc:edge(a,a.rsplit('-rrh',1)[0],1.)
    for r in rings:
        for i in range(4):edge(f'anEx{r}-r{i}',f'anEx{r}-r{(i+1)%4}',10.)
    for u,v in [('anEx11-r0','anEx12-r0'),('anEx12-r0','anIn1-c'),('anIn1-c','anEx11-r0'),('anEx21-r0','anEx22-r0'),('anEx22-r0','anIn2-c'),('anIn2-c','anEx21-r0'),('anEx31-r0','anIn3-c')]:edge(u,v,40.)
    for i,j in [(1,2),(2,3),(3,1)]:edge(f'anIn{i}-c',f'anIn{j}-c',100.)
    edges=list(g.edges());ix={e:i for i,e in enumerate(edges)};H=np.zeros((len(edges),len(loc),len(loc)),dtype=np.int8)
    paths=dict(nx.all_pairs_shortest_path(g))
    for l,k in product(range(len(loc)),repeat=2):
        p=paths[loc[l]][loc[k]]
        for e in zip(p,p[1:]):H[ix[e],l,k]=1
    rates=np.array([g.edges[e]['rate'] for e in edges]);assert len(loc)==90 and len(routers)==23 and len(edges)==240 and nx.is_strongly_connected(g)
    assert np.all(H.sum(axis=0)==np.array([[len(paths[u][v])-1 for v in loc] for u in loc]))
    return H,rates,g,loc

if __name__=='__main__':
    H,r,g,loc=topology2();print('nodes',len(g),'locations',len(loc),'directed arcs',len(r),'rates',dict(zip(*np.unique(r,return_counts=True))),'max hops',H.sum(axis=0).max()); print('delay Gbit^-1',np.einsum('elk,e->lk',H,1/r).max())
