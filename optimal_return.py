"""
optimal_return.py - Her haritada ULASILABILECEK EN YUKSEK ortalama odul (Sila)
Deger yinelemesi (AIMA, MDP bolumu), 100 adim siniri, slip=0.2. final_return'un beklenen tavani budur.
"""
import numpy as np
from evorl.maps import train_maps,test_maps
from evorl.env import ACTIONS
def opt(e):
    def mv(p,a):
        r,c=p[0]+ACTIONS[a][0],p[1]+ACTIONS[a][1]
        return (r,c) if 0<=r<e.rows and 0<=c<e.cols and e.grid[r][c]!='#' else p
    V={(r,c):0. for r in range(e.rows) for c in range(e.cols) if e.grid[r][c]!='#'}
    for _ in range(e.max_steps):   # finite horizon, undiscounted original return
        N={}
        for p in V:
            if e.grid[p[0]][p[1]] in 'GH': N[p]=0.;continue
            def q(a):
                t=0
                for b,w in((a,.8),((a+1)%4,.1),((a+3)%4,.1)):
                    n=mv(p,b);g=e.grid[n[0]][n[1]]
                    t+=w*(1. if g=='G' else -1. if g=='H' else -.04+V[n])
                return t
            N[p]=max(q(a) for a in range(4))
        V=N
    return V[e.start]
for n,m in(('train',train_maps()),('test',test_maps())):
    v=[opt(e) for e in m];print(n,np.round(v,3),'mean',round(np.mean(v),3))
