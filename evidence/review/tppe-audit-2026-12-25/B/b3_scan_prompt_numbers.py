"""Search for any simple configuration of main's RunningQ (equal keys v=0.7, phase 0, read at pi) that yields
the brief's figures 0.6948 (n=2) and 0.7351 (n=8) at 100,000 keys. Uses the exact model of b1_runningq_model.py."""
import importlib.util,sys,io,contextlib
spec=importlib.util.spec_from_file_location("m","b1_runningq_model.py"); m=importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(m)
hits=[]
for W in (0.1,0.5,1.0,1.5,2.0,10.0,100.0,1000.0):
  for eps in (1e-4,1e-3,1e-2,1e-1):
    for N in (10_000,100_000):
      r2=m.run(2,N,eps=eps,W=W)[0]['pi']; r8=m.run(8,N,eps=eps,W=W)[0]['pi']
      ok2=isinstance(r2,float) and abs(r2-0.6948)<5e-5; ok8=isinstance(r8,float) and abs(r8-0.7351)<5e-5
      if ok2 or ok8: hits.append((W,eps,N,r2,r8))
print("configs matching either figure:",hits)
