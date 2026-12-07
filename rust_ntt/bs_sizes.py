"""复刻 Chudnovsky 二进制分裂的乘法尺寸递推（只算 bit 长度，不算大数）。
校准点（来自 final_v5 / final_v6 报告的实测探针）：
  d=1e8 位 → 7,051,368 项；每项 Q 自然增长 70.6656 bits；BPT=47.1104 bits/项
  根节点 Q 截断前 498,289,473 bits，截断后 3.32193e8 bits；T/Q ≈ 2^23
"""
import math
LEAF=32
NTERMS=7_051_368
GROW=70.6656
BPT=47.1104
E0=3.32193e8
GUARD=64

records=[]   # (depth, site, bits_a, bits_b)

def sim(a,b,depth,E):
    m=b-a
    nat=GROW*m
    if m<=LEAF:
        # 叶子：P/Q/T 均为精确整数，长度≈nat
        return (nat, nat+23, nat)
    mid=a+int(m*0.5)
    El=E+1.0
    Er=E-BPT*(mid-a)-1.0
    Ql,Tl,Pl=sim(a,mid,depth+1,El)
    Qr,Tr,Pr=sim(mid,b,depth+1,Er)
    # 合并前的四类乘法（site: 0=P 1=Q 2=t1 3=t2）
    if depth>0 or True:
        records.append((depth,0,Pl,Pr))
    records.append((depth,1,Ql,Qr))
    records.append((depth,2,Qr,Tl))
    records.append((depth,3,Pl,Tr))
    Lq=Ql+Qr
    Lt=max(Qr+Tl, Pl+Tr)+1
    Lp=Pl+Pr
    # 截断量：s ≈ min(Lq-E, min(Lq,Lt)-keep) - guard，且不把 Q 移空
    s=min(Lq-E, min(Lq,Lt)-GUARD-1)-GUARD
    if E<0: s=0                    # 右子树深层：不截断，保持精确
    if s<0: s=0
    Q=Lq-s; T=Lt-s; P=Lp-s
    assert Q>0 and T>0 and P>0,(depth,Q,T,P)
    return (Q,T,P)

sim(0,NTERMS,0,E0)
print("总乘法记录:",len(records))
print("根节点:", [r for r in records if r[0]==0])

# ---- 按深度汇总 ----
from collections import defaultdict
byd=defaultdict(list)
for d,site,ba,bb in records: byd[d].append((site,ba,bb))
print("\n=== 各深度四类乘法尺寸 (Mbit) ===")
print("%-5s %8s %14s %14s %14s %14s"%("depth","节点数","P=Pl·Pr","Q=Ql·Qr","t1=Qr·Tl","t2=Pl·Tr"))
for d in sorted(byd)[:9]:
    v=byd[d]; nodes=len(v)//4
    av=[sum(x[1] for x in v if x[0]==s)/max(1,len([x for x in v if x[0]==s]))/1e6 for s in range(4)]
    bv=[sum(x[2] for x in v if x[0]==s)/max(1,len([x for x in v if x[0]==s]))/1e6 for s in range(4)]
    print("%-5d %8d %7.1f×%-6.1f %7.1f×%-6.1f %7.1f×%-6.1f %7.1f×%-6.1f"%(
        d,nodes,av[0],bv[0],av[1],bv[1],av[2],bv[2],av[3],bv[3]))

# ---- Rust 补齐惩罚 ----
# 双模 bb≈41 bit/limb，需 n/2 >= max(bits)/bb，n 必须是 2 的幂
BB=41.0
def rust_n(ba,bb):
    need=2*max(ba,bb)/BB
    return 2**math.ceil(math.log2(max(need,8)))
def ideal_n(ba,bb):
    return 2*max(ba,bb)/BB
print("\n=== Rust 2 幂补齐惩罚（全树，按乘法次数加权）===")
tot=0; waste=0; hist=defaultdict(int)
for d,site,ba,bb in records:
    n=rust_n(ba,bb); i=ideal_n(ba,bb)
    w=n/i; tot+=1; waste+=w; hist[round(w,1)]+=1
print("  平均补齐因子 = %.4fx  (理论区间 [1,2)，均匀对数分布期望 ~1.44x)"%(waste/tot))
print("  最坏补齐因子 = %.4fx"%max(rust_n(ba,bb)/ideal_n(ba,bb) for _,_,ba,bb in records))
print("  分布(因子→次数):", dict(sorted(hist.items())))

# 大尺寸段（FLINT 接管，即 max bits > 1024*64）单独统计
big=[(d,s,ba,bb) for d,s,ba,bb in records if max(ba,bb)>1024*64]
print("\n  大尺寸乘法(>1024 limbs, FLINT 段) 共 %d 次，平均补齐 %.4fx"%(
    len(big), sum(rust_n(ba,bb)/ideal_n(ba,bb) for _,_,ba,bb in big)/len(big)))
print("  该段 Rust 需要的不同 2 幂 N 个数:",len(set(rust_n(ba,bb) for _,_,ba,bb in big)))

# 导出代表尺寸供实测
print("\n=== 代表尺寸（供 tri_bench 实测）===")
for d in [0,1,2,4,8]:
    v=[x for x in byd[d] if x[0]==1]  # Q=Ql·Qr
    if v:
        ba=sum(x[1] for x in v)/len(v); bb=sum(x[2] for x in v)/len(v)
        print("  depth=%d  Q 乘法 %.1f×%.1f Mbit → %d×%d limbs(64b)"%(
            d,ba/1e6,bb/1e6,int(ba/64),int(bb/64)))
