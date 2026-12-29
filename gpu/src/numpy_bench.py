"""NumPy 对照：a) 平时写法，逐个因子、逐个打乱算；b) 写成矩阵乘法，交给 MKL / OpenBLAS"""
import numpy as np,json,time,csv
D='./';M=json.load(open(D+'meta.json',encoding='utf-8'));T,N=M['T'],M['N'];K=100;t0,n=2400,6
X=np.stack([np.fromfile(D+f'f{k:03d}.i16',np.int16,count=(t0+n)*N).reshape(-1,N)[t0:] for k in range(K)],1);R=np.stack([np.fromfile(D+f'label{h}.i16',np.int16).reshape(T,N)[t0:t0+n] for h in(1,5)],1);g=np.random.default_rng(0)
def fl(a):m=a>-32768;return np.where(m,a,0).astype(np.float32)/30000,m.astype(np.float32)
def loop(P):
    pm=[g.permutation(N) for _ in range(P)];s=time.perf_counter()
    for t in range(n):
        for h in range(2):
            r=R[t,h]
            for q in pm:
                y=r[q];my=y>-32768
                for k in range(K):
                    x=X[t,k];m=(x>-32768)&my;a=x[m].astype(np.float32);b=y[m].astype(np.float32);np.corrcoef(a,b)[0,1]
    return time.perf_counter()-s
def mat(P):
    pm=np.stack([g.permutation(N) for _ in range(P)]);s=time.perf_counter()
    for t in range(n):
        x,mx=fl(X[t]);x2=x*x
        for h in range(2):
            r,mr=fl(R[t,h]);y=r[pm].T;my=mr[pm].T;c=mx@my;sx=x@my;sy=mx@y;sxx=x2@my;syy=mx@(y*y);sxy=x@y
            with np.errstate(all='ignore'):(c*sxy-sx*sy)/np.sqrt((c*sxx-sx*sx)*(c*syy-sy*sy))
    return time.perf_counter()-s
w=csv.writer(open('numpy.csv','w',newline=''));w.writerow(['version','P','days','pairs','median_s','gpairs_per_s'])
for nm,f,P in(('numpy_loop',loop,2),('numpy_blas',mat,256)):
    f(1);v=sorted(f(P) for _ in range(3))[1];p=K*2*P*n*N;w.writerow([nm,P,n,p,v,p/v/1e9]);print(nm,round(v,3),'秒',round(p/v/1e9,3),'十亿对/秒',flush=True)
