# For every failing check of runs 06 to 09: what the float32 reference (R32) says at that position.
import sys, hashlib, numpy as np
V=248320; d=sys.argv[1]; runs=sys.argv[2]
def L(n): return np.fromfile(d+'/'+n,dtype='<f4').reshape(33,V)
def top(v,k): return np.argsort(-v,kind='stable')[:k]
def parse(path):
    out={}; cur=None
    for line in open(path):
        h,_,rest=line.rstrip('\n').partition(' ')
        if h=='case': cur=rest; out[cur]={'pos':[], }
        elif cur and h=='greedy32': out[cur]['greedy']=[int(x) for x in rest.split()]
        elif cur and h=='ids': out[cur]['ids']=[int(x) for x in rest.split()[1:]]
        elif cur and h=='gate3': out[cur]['gate3']=rest
        elif cur and h=='pos': out[cur]['pos'].append(rest)
    return out
for run,label,setting in (('06','8bit','gather-sdpa'),('07','4bit','gather-sdpa'),('08','8bit','paged-decode'),('09','4bit','paged-decode')):
    ours=parse(f'{runs}/run-{run}-{label}-{setting}.txt'); ref=parse(f'{runs}/../{label}-reference.txt')
    print(f'run {run} {label} {setting}')
    for case,c in ours.items():
        S=L(f'{label}-{case}.S.f32'); R=L(f'{label}-{case}.R32.f32'); O=L(f'{label}-{case}.ours-{setting}.f32')
        for line in c['pos']:
            if 'g6 FAIL' in line:
                j=int(line.split()[0]); ts,tr,to=(set(top(x[j],10).tolist()) for x in (S,R,O))
                s11=[round(float(S[j][i]),4) for i in top(S[j],12)[8:12]]
                print(f'  gate 6 {case} pos {j}: ours&S {len(to&ts)}  ours&R32 {len(to&tr)}  S&R32 {len(ts&tr)}  S values at ranks 9-12 {s11}')
        if 'NO counted' in c.get('gate3',''):
            g,r=c['greedy'],ref[case]['greedy']; k=next(i for i in range(32) if g[i]!=r[i])
            print(f'  gate 3 {case}: first differing id at {k}: ours {g[k]} reference {r[k]}; prompt ids {len(ref[case]["ids"])}')
            if k<33 and len(ref[case]['ids'])>=1:
                # position k of S is the step that chose id k when the fed ids equal the greedy ids so far
                same_prefix = ref[case]['greedy'][:k]==[int(x) for x in open(f'{runs}/../{label}-reference.txt').read().split('case '+case)[1].split('fed32 ')[1].split('\n')[0].split()][:k]
                if same_prefix:
                    a=top(S[k],2); print(f'    at that step (same fed prefix): S top-2 {a.tolist()} gap {float(S[k][a[0]]-S[k][a[1]]):.4f}; R32 argmax {int(top(R[k],1)[0])}; ours argmax {int(top(O[k],1)[0])}')
                else: print('    the fed prefix differs from the greedy prefix before that step')
for label in ('8bit','4bit'):
    for case in ('chat-b02','chat-b04','p1-64','p1-256','p1-1024','one'):
        a=hashlib.sha256(open(f'{d}/{label}-{case}.ours-gather-sdpa.f32','rb').read()).hexdigest(); b=hashlib.sha256(open(f'{d}/{label}-{case}.ours-paged-decode.f32','rb').read()).hexdigest()
        A=L(f'{label}-{case}.ours-gather-sdpa.f32'); B=L(f'{label}-{case}.ours-paged-decode.f32')
        print(f'gather vs paged {label} {case}: bit_identical {"yes" if a==b else "no"} max_abs {float(np.abs(A-B).max()):.6f}')
