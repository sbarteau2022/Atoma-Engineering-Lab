# Generated from the cells that produced evidence/history-growth (claude-science run record). Run from a folder that has project/atoma-engineering-lab/evidence.

# ---- cell ----
import os, tarfile, subprocess, collections, hashlib, json
W=os.environ.get('CS_WORKDIR', os.getcwd()); C=os.path.join(W,'.cache','runs'); os.makedirs(C,exist_ok=True)
E=None
for cand in ['project/atoma-engineering-lab/evidence','../atoma-engineering-lab/evidence', os.path.join(W,'project/atoma-engineering-lab/evidence')]:
    if os.path.isdir(cand): E=os.path.abspath(cand); break
print('evidence at',E, 'cwd',os.getcwd())
arch={'c1':'mem/corpus-c1/sessions.tgz','c2':'mem/corpus-c2/sessions.tar.xz','c3':'mem/corpus-c3/sessions.tar.xz',
 'har1_live1_beam':'harness/har1-api/live-1/beam-raw.tar.xz','har1_live2_beam':'harness/har1-api/live-2/beam-raw.tar.xz',
 'har1_live2_nemo':'harness/har1-api/live-2/nemotron35vl-raw.tar.xz','srv_P4':'m1/ts1c/fd0e237/runs/P-4bit.tar.gz','srv_P8':'m1/ts1c/fd0e237/runs/P-8bit.tar.gz'}
for k,a in arch.items():
    d=os.path.join(C,k)
    if not os.path.isdir(d):
        os.makedirs(d); 
        with tarfile.open(os.path.join(E,a)) as t: t.extractall(d,filter='data')
    tot=sum(os.path.getsize(os.path.join(r,f)) for r,_,fs in os.walk(d) for f in fs)
    print(k, 'archive', os.path.getsize(os.path.join(E,a)), 'unpacked', tot)
# structure samples
for k in ['c1','c2','har1_live1_beam','srv_P4']:
    d=os.path.join(C,k); out=subprocess.run(['bash','-c',f'cd {d} && find . -maxdepth 4 | head -25'],capture_output=True,text=True).stdout; print('==',k); print(out)


# ---- cell ----
import os, re, json, hashlib, lzma, glob, collections
import pandas as pd
C=os.path.join(os.environ.get('CS_WORKDIR',os.getcwd()),'.cache','runs')
def sessions():
    for corpus in ['c1','c2','c3','har1_live1_beam','har1_live2_beam','har1_live2_nemo']:
        for rec in glob.glob(os.path.join(C,corpus,'**','record'),recursive=True):
            if os.path.isdir(os.path.join(rec,'exchanges')):
                yield corpus, os.path.dirname(rec)
def cat(rel):
    if '/exchanges/' in rel:
        for s in ['request.json','forwarded.json','response.body']:
            if rel.endswith(s): return 'relay.'+s.split('.')[0]
        return 'relay.other'
    if '/transcript/' in rel:
        return 'run.transcript.'+('request' if 'request' in rel else 'response')
    if '/store/' in rel: return 'run.store'
    if '/work/' in rel: return 'run.workspace'
    return 'logs/other'
rows=[]; turnrows=[]
for corpus, sd in sessions():
    by=collections.Counter(); hashes={}; files=0
    for r,_,fs in os.walk(sd):
        for f in fs:
            p=os.path.join(r,f); b=open(p,'rb').read(); rel=os.path.relpath(p,sd)
            by[cat('/'+rel)]+=len(b); files+=1
            hashes[hashlib.sha256(b).hexdigest()]=len(b)
    reqs=sorted(glob.glob(os.path.join(sd,'record','exchanges','*.request.json')))
    msg_unique={}; msg_total=0; prev=None
    for i,q in enumerate(reqs):
        raw=open(q,'rb').read()
        try:
            j=json.loads(raw); msgs=j.get('messages',[])
        except Exception: msgs=[]
        newb=0
        for m in msgs:
            mb=json.dumps(m,sort_keys=True).encode(); h=hashlib.sha256(mb).hexdigest(); msg_total+=len(mb)
            if h not in msg_unique: msg_unique[h]=len(mb); newb+=len(mb)
        turnrows.append(dict(corpus=corpus,session=os.path.basename(sd),turn=i+1,req_bytes=len(raw),n_msgs=len(msgs),new_msg_bytes=newb))
    total=sum(by.values())
    rows.append(dict(corpus=corpus,session=os.path.relpath(sd,os.path.join(C,corpus)),turns=len(reqs),files=files,total=total,
                     filedup_unique=sum(hashes.values()),msg_total=msg_total,msg_unique=sum(msg_unique.values()),**by))
S=pd.DataFrame(rows).fillna(0); T=pd.DataFrame(turnrows)
os.makedirs('history-growth',exist_ok=True); S.to_csv('history-growth/sessions.csv',index=False); T.to_csv('history-growth/turns.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
g=S.groupby('corpus').agg(sessions=('session','count'),turns_med=('turns','median'),turns_max=('turns','max'),
   total_MB=('total',lambda x:x.sum()/1e6),per_session_med_MB=('total',lambda x:x.median()/1e6),per_session_max_MB=('total',lambda x:x.max()/1e6),
   filedup_MB=('filedup_unique',lambda x:x.sum()/1e6))
print(g.round(2))
cats=[c for c in S.columns if c.startswith(('relay.','run.','logs'))]
share=(S.groupby('corpus')[cats].sum().T/S.groupby('corpus')['total'].sum()).round(3)
print(share)
m=S[S.msg_total>0]; print('message-level dedup: requests carry', round(m.msg_total.sum()/1e6,1),'MB of messages, unique',round(m.msg_unique.sum()/1e6,2),'MB, ratio',round(m.msg_total.sum()/m.msg_unique.sum(),1))


# ---- cell ----
import numpy as np, lzma, subprocess
S=pd.read_csv('history-growth/sessions.csv'); T=pd.read_csv('history-growth/turns.csv')
S['new_info']=S.msg_unique+S['relay.response']
S['amplification']=S.total/S.new_info.clip(lower=1)
for corpus,g in S[S.turns>=3].groupby('corpus'):
    b=np.polyfit(np.log(g.turns),np.log(g.total),1)[0]; bi=np.polyfit(np.log(g.turns),np.log(g.new_info),1)[0]
    print(f'{corpus:16s} n={len(g):3d} stored~turns^{b:.2f}  new-info~turns^{bi:.2f}  amplification median {g.amplification.median():.1f}x max {g.amplification.max():.1f}x')
# within-session: request size vs turn
T['corp_sess']=T.corpus+'/'+T.session
sl=[]
for k,g in T.groupby('corp_sess'):
    if len(g)>=8: sl.append(np.polyfit(g.turn,g.req_bytes,1)[0])
print('request bytes grow per turn: median slope',int(np.median(sl)),'B/turn; new message bytes per turn median',int(T.new_msg_bytes.median()),'mean',int(T.new_msg_bytes.mean()))
# biggest session
big=S.sort_values('total').iloc[-1]; print('largest session',big.corpus,big.session,'turns',big.turns,'stored MB',round(big.total/1e6,1),'new info MB',round(big.new_info/1e6,2))
# compression check on 6 sessions: xz whole dir tar vs xz of deduped unique content
C=os.path.join(os.environ.get('CS_WORKDIR',os.getcwd()),'.cache','runs')
samp=S[S.corpus.isin(['c3','c2'])].sample(6,random_state=1)
for _,r in samp.iterrows():
    base=os.path.join(C,r.corpus); d=[p for p in glob.glob(os.path.join(base,'**',os.path.basename(r.session)),recursive=True) if os.path.isdir(p)][0]
    raw=subprocess.run(['tar','-C',os.path.dirname(d),'-cf','-',os.path.basename(d)],capture_output=True).stdout
    xz=len(lzma.compress(raw,preset=6))
    print(r.corpus,r.session,'turns',r.turns,'stored',r.total,'xz',xz,'ratio',round(r.total/xz,1),'new_info',int(r.new_info))


# ---- cell ----
T=pd.read_csv('history-growth/turns.csv'); T['cs']=T.corpus+'/'+T.session
T=T[~T.session.str.contains('outage')]
ex=[];exn=[]
for k,g in T.groupby('cs'):
    if len(g)>=20:
        g=g.sort_values('turn'); cs=g.req_bytes.cumsum(); cn=g.new_msg_bytes.cumsum()
        t=g.turn.values; m=t>=5
        ex.append(np.polyfit(np.log(t[m]),np.log(cs.values[m]),1)[0]); exn.append(np.polyfit(np.log(t[m]),np.log(cn.values[m]),1)[0])
print('sessions>=20 turns:',len(ex),' cumulative stored request bytes ~ turn^%.2f (IQR %.2f-%.2f)'%(np.median(ex),*np.percentile(ex,[25,75])),
      '; cumulative new bytes ~ turn^%.2f (IQR %.2f-%.2f)'%(np.median(exn),*np.percentile(exn,[25,75])))
# server run records
for k in ['srv_P4','srv_P8']:
    d=glob.glob(os.path.join(C,k,'*'))[0]
    for f in sorted(os.listdir(d)):
        print(k,f,os.path.getsize(os.path.join(d,f)))
d=glob.glob(os.path.join(C,'srv_P4','*'))[0]
for f in ['core.log','decisions.log','forward.log','inputs.log','regulator.log']:
    b=open(os.path.join(d,f),'rb').read(); print(f, repr(b[:300]))


# ---- cell ----
d=glob.glob(os.path.join(C,'srv_P4','*'))[0]
tags={'forward.log':b'om-drive-forward-step','decisions.log':b'om-sched-decision\x01','inputs.log':b'om-sched-input\x03','regulator.log':b'om-regulator-receipt','core.log':b'om-core-'}
steps=open(os.path.join(d,'forward.log'),'rb').read().count(tags['forward.log'])
tot=0
for f,t in tags.items():
    b=open(os.path.join(d,f),'rb').read(); n=b.count(t); tot+=len(b)
    print(f,len(b),'records',n,'bytes/record',round(len(b)/max(n,1)),'bytes per forward step',round(len(b)/steps,1))
print('forward steps',steps,'total bytes',tot,'per step',round(tot/steps),'xz',len(lzma.compress(b''.join(open(os.path.join(d,f),'rb').read() for f in tags),preset=6)))
import subprocess
print(subprocess.run(['bash','-c','ls project/atoma-engineering-lab/evidence/m1/ts1c/fd0e237/; head -c 1500 project/atoma-engineering-lab/evidence/m1/ts1c/fd0e237/*.txt 2>/dev/null | head -60'],capture_output=True,text=True).stdout)


# ---- cell ----
import hashlib, lzma, zlib, os, glob
def lcp(a,b):
    n=min(len(a),len(b)); i=0
    # fast block compare
    step=4096
    while i+step<=n and a[i:i+step]==b[i:i+step]: i+=step
    while i<n and a[i]==b[i]: i+=1
    return i
res=[]
for corpus, sd in sessions():
    ex=os.path.join(sd,'record','exchanges')
    reqs=sorted(glob.glob(os.path.join(ex,'*.request.json')))
    stored=sum(os.path.getsize(os.path.join(r,f)) for r,_,fs in os.walk(sd) for f in fs)
    prev=b''; prevf=b''; delta_bytes=0; stream=[]; ok=True
    for q in reqs:
        a=open(q,'rb').read(); k=lcp(prev,a); suf=a[k:]
        # reconstruct check: prefix of prev + suffix
        if hashlib.sha256(prev[:k]+suf).digest()!=hashlib.sha256(a).digest(): ok=False
        stream.append(k.to_bytes(8,'little')+suf); prev=a
        fw=q.replace('.request.json','.forwarded.json')
        if os.path.exists(fw):
            b=open(fw,'rb').read(); k2=lcp(prevf,b); stream.append(k2.to_bytes(8,'little')+b[k2:]); prevf=b
        rb=q.replace('.request.json','.response.body')
        if os.path.exists(rb): stream.append(open(rb,'rb').read())
    raw=b''.join(stream)
    logs=sum(os.path.getsize(os.path.join(sd,'record',f)) for f in ['relay.log','relay.head','timings.log'] if os.path.exists(os.path.join(sd,'record',f)))
    res.append(dict(corpus=corpus,session=os.path.basename(sd),turns=len(reqs),stored=stored,delta=len(raw),delta_xz=len(lzma.compress(raw,preset=6)),chain_log=logs,reconstruct_ok=ok))
D=pd.DataFrame(res); D.to_csv('history-growth/lossless.csv',index=False)
D['outage']=D.session.str.contains('outage')
g=D.groupby('corpus').agg(n=('session','count'),stored_MB=('stored',lambda x:x.sum()/1e6),delta_MB=('delta',lambda x:x.sum()/1e6),delta_xz_MB=('delta_xz',lambda x:x.sum()/1e6),chain_MB=('chain_log',lambda x:x.sum()/1e6),all_ok=('reconstruct_ok','all'))
g['stored/delta_xz']=g.stored_MB/g.delta_xz_MB
print(g.round(3)); print('TOTAL stored',round(D.stored.sum()/1e6,1),'MB  delta+xz',round(D.delta_xz.sum()/1e6,2),'MB  ratio',round(D.stored.sum()/D.delta_xz.sum(),1))
L=D[~D.outage & (D.turns>=20)]
for col in ['stored','delta_xz']:
    print(col,'~ turns^%.2f'%np.polyfit(np.log(L.turns),np.log(L[col]),1)[0])
print('per turn, sessions>=20 turns: stored median',int((L.stored/L.turns).median()),'B/turn; delta+xz median',int((L.delta_xz/L.turns).median()),'B/turn; chain log',int((L.chain_log/L.turns).median()),'B/turn')


# ---- cell ----
rest={}
for corpus, sd in sessions():
    buf=[]
    for r,_,fs in os.walk(sd):
        for f in fs:
            p=os.path.join(r,f); rel='/'+os.path.relpath(p,sd)
            if cat(rel)=='logs/other': buf.append(open(p,'rb').read())
    rest[(corpus,os.path.basename(sd))]=(sum(map(len,buf)),len(lzma.compress(b''.join(buf),preset=6)))
D['other_raw']=[rest[(c,s)][0] for c,s in zip(D.corpus,D.session)]; D['other_xz']=[rest[(c,s)][1] for c,s in zip(D.corpus,D.session)]
D['lossless_total']=D.delta_xz+D.other_xz
D.to_csv('history-growth/lossless.csv',index=False)
g=D.groupby('corpus')[['stored','lossless_total','other_xz']].sum()/1e6; g['ratio']=g.stored/g.lossless_total; print(g.round(3))
print('ALL: stored %.1f MB -> lossless %.2f MB (%.0fx)'%(D.stored.sum()/1e6,D.lossless_total.sum()/1e6,D.stored.sum()/D.lossless_total.sum()))
L=D[~D.session.str.contains('outage') & (D.turns>=5)]
print('per session (>=5 turns, n=%d): stored median %.2f MB, p95 %.2f MB; lossless median %.1f kB, p95 %.1f kB'%(len(L),L.stored.median()/1e6,L.stored.quantile(.95)/1e6,L.lossless_total.median()/1e3,L.lossless_total.quantile(.95)/1e3))
print('per turn: lossless median %.0f B'%((L.lossless_total/L.turns).median()))


# ---- cell ----
d=glob.glob(os.path.join(C,'srv_P4','*'))[0]; steps=8282
sz={}
for f in ['core.log','decisions.log','forward.log','inputs.log','regulator.log','manifest.bin']:
    b=open(os.path.join(d,f),'rb').read(); sz[f]=(len(b),len(lzma.compress(b,preset=6)))
    print(f'{f:14s} raw {sz[f][0]:>8d}  xz {sz[f][1]:>8d}  xz B/step {sz[f][1]/steps:6.1f}')
tot_xz=sum(v[1] for v in sz.values()); inp_xz=sz['inputs.log'][1]+sz['manifest.bin'][1]
print('server record: raw %.0f B/step, xz %.0f B/step, inputs+manifest only xz %.1f B/step'%(sum(v[0] for v in sz.values())/steps,tot_xz/steps,inp_xz/steps))
srv={'raw':sum(v[0] for v in sz.values())/steps,'xz':tot_xz/steps,'inputs_xz':inp_xz/steps}
# Projections. ASSUMPTIONS (mine, labelled): one engine step per generated token; consumer = 2 h/day of generation at 30 tok/s; enterprise seat = 8 h/day;
# harness: consumer 20 sessions/day, enterprise seat 60/day, sessions at the measured median 25 turns.
L=D[~D.session.str.contains('outage') & (D.turns>=5)]
h_store_turn=(L.stored/L.turns).median(); h_ll_turn=(L.lossless_total/L.turns).median()
def per_day(hours,sess,mode):
    steps=hours*3600*30
    s={'today':steps*srv['raw'],'lossless':steps*srv['xz'],'inputs_only':steps*srv['inputs_xz']}[mode]
    h={'today':sess*25*h_store_turn,'lossless':sess*25*h_ll_turn,'inputs_only':sess*25*h_ll_turn}[mode]
    return s,h
for who,hours,sess in [('consumer',2,20),('enterprise seat',8,60)]:
    for mode in ['today','lossless','inputs_only']:
        s,h=per_day(hours,sess,mode); print(f'{who:16s} {mode:12s} server {s/1e6:8.1f} MB/day  harness {h/1e6:7.1f} MB/day  total/yr {(s+h)*365/1e9:7.1f} GB  days to fill 20 GB {20e9/(s+h):8.0f}')
# within-session superlinear extrapolation from measured exponent
b=np.polyfit(np.log(L[L.turns>=20].turns),np.log(L[L.turns>=20].stored),1)
for n in [94,250,500,1000]:
    print('session of',n,'turns: stored today ~%.0f MB (fit), lossless ~%.2f MB at measured per-turn median'%(np.exp(np.polyval(b,np.log(n)))/1e6,n*h_ll_turn/1e6))

