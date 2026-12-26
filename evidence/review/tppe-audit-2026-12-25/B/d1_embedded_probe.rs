use om_torus::kernel::Kernel;
use std::f64::consts::PI;
fn main(){
  // equal keys value 0.7, total weight 1.5, eps 1e-3, read at phase reversal
  for n in [1u32,2,4,8,16,24,32]{
    for big_n in [100usize,1_000,10_000,100_000,1_000_000]{
      let k=Kernel::new(n,1e-3,0.0).unwrap();
      let w=1.5/big_n as f64;
      let mut f=k.start(); let mut q=k.start_q();
      let mut qerr=None;
      for _ in 0..big_n{ f.push(k,w,0.0,0.7).unwrap(); if qerr.is_none(){ if let Err(e)=q.push(k,w,0.0,0.7){qerr=Some(e);} } }
      let rf=f.readout(k,PI).unwrap();
      let rq=match qerr{Some(e)=>format!("push {:?}",e),None=>match q.readout(k,PI){Ok(v)=>format!("{:.6}",v),Err(e)=>format!("{:?}",e)}};
      // same phase read (no reversal)
      let rq0=match q.readout(k,0.0){Ok(v)=>format!("{:.9}",v),Err(e)=>format!("{:?}",e)};
      println!("n={n:2} N={big_n:8} f64@pi err={:.2e}  Q@pi={rq}  Q@0={rq0}", (rf-0.7).abs());
    }
  }
  // weight 1 keys, n=24
  for n in [24u32,32]{ let k=Kernel::new(n,1e-3,0.0).unwrap(); let mut q=k.start_q();
    for i in 0..1000{ if let Err(e)=q.push(k,1.0,0.0,0.7){println!("n={n} push {i} {:?}",e);break;} }
    println!("n={n} 1000 keys w=1: @pi {:?} @0 {:?} wsum {}", q.readout(k,PI), q.readout(k,0.0), q.weight_sum().to_f64()); }
  // leak case
  for leak in [1.0/4096.0, 1.0/65536.0]{ let k=Kernel::new(2,1e-3,leak).unwrap(); let mut q=k.start_q(); let mut f=k.start();
    for _ in 0..200_000{ q.push(k,1e-3,0.3,0.7).unwrap(); f.push(k,1e-3,0.3,0.7).unwrap(); }
    println!("leak {leak:.2e}: Q@0.3 {:?} Q@0.3+pi {:?} f64 {:?}", q.readout(k,0.3), q.readout(k,0.3+PI), f.readout(k,0.3+PI)); }
}
