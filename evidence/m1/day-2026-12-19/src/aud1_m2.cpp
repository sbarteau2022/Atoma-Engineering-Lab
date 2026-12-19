#include <cstring>
#include "rt_paged_sdpa.h"
#include <atomic>
#include <cstdio>
#include <iostream>
#include <thread>
namespace mx=mlx::core;
static std::atomic<int> ready{0}, errs{0};
static void one(int D, mx::Stream s){ try{
  const int Hq=2,Hkv=2,P=16,ctx=16; const int pf=2*P*Hkv*D;
  auto a=[&](mx::Shape sh,mx::Dtype t){auto x=mx::zeros(sh,t,s); mx::eval(x); return x;};
  mx::array pool=a({2,pf},mx::bfloat16), bt=a({1},mx::uint32), q=a({Hq,1,D},mx::bfloat16), k=a({Hkv,1,D},mx::bfloat16), v=a({Hkv,1,D},mx::bfloat16);
  rt::PagedKvView kv{&pool,&bt,uint32_t(ctx),uint32_t(P),uint32_t(pf),0};
  rt::PagedSdpaSelect sel; sel.kind=rt::PagedSdpaSelect::kVector1Pass;
  ++ready; while(ready<2){}
  auto o=rt::paged_sdpa(q,k,v,kv,0.1f,sel,s); (void)o;
 }catch(const std::exception&e){++errs; fprintf(stderr,"thread D=%d threw: %s\n",D,e.what());} }
int main(){ auto* before=std::cout.rdbuf(); auto s1=mx::new_thread_unsafe_stream(mx::Device::gpu), s2=mx::new_thread_unsafe_stream(mx::Device::gpu);
 std::thread a(one,64,s1),b(one,128,s2); a.join(); b.join();
 bool same=std::cout.rdbuf()==before; std::cout<<"COUT-ALIVE"<<std::endl; fprintf(stderr,"cout restored: %s, threw: %d\n",same?"yes":"NO",errs.load()); if(!same) std::cout.rdbuf(before); return same&&errs==0?0:1; }
