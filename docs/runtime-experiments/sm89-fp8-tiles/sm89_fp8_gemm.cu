// Isolated synthetic GEMM; no dependency except public CUTLASS 3.9.2 + CUDA 12.8.
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/float8.h>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace cg = cutlass::gemm;
using fp8 = cutlass::float_e4m3_t;
using RM = cutlass::layout::RowMajor;
using CM = cutlass::layout::ColumnMajor;
using Epilogue = cutlass::epilogue::thread::LinearCombination<float,4,float,float>;

void ck(cudaError_t s) { if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
void ck(cutlass::Status s) { if(s!=cutlass::Status::kSuccess) throw std::runtime_error(cutlassGetStatusString(s)); }

template<class T> struct Dev {
  T* p=nullptr;
  explicit Dev(size_t n) { if(n) ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))); }
  ~Dev() { if(p) cudaFree(p); }
  Dev(Dev const&)=delete;
  Dev& operator=(Dev const&)=delete;
};
struct Stream {
  cudaStream_t s{};
  Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
  ~Stream(){cudaStreamDestroy(s);}
};
struct Event {
  cudaEvent_t e{};
  Event(){ck(cudaEventCreate(&e));}
  ~Event(){cudaEventDestroy(e);}
};
struct Prng {
  uint32_t x;
  uint32_t next(){ x^=x<<13; x^=x>>17; x^=x<<5; return x; }
};
struct Op {
  virtual ~Op()=default;
  virtual void run(cudaStream_t s)=0;
  virtual const char* name() const=0;
};
template<int M,int N> struct Tile final : Op {
  using G=cg::device::GemmUniversal<fp8,RM,fp8,CM,float,RM,float,
    cutlass::arch::OpClassTensorOp,cutlass::arch::Sm89,cg::GemmShape<M,N,64>,
    cg::GemmShape<M/2,N/2,64>,cg::GemmShape<16,8,32>,Epilogue,
    cg::threadblock::GemmIdentityThreadblockSwizzle<>,3,16,16,cutlass::arch::OpMultiplyAdd>;
  G g;
  std::unique_ptr<Dev<uint8_t>> ws;
  const char* label;
  Tile(int m,int n,int k,fp8 const* a,fp8 const* b,float const* c,float* d,
       cudaStream_t s,const char* l):label(l) {
    typename G::Arguments args(cg::GemmUniversalMode::kGemm,{m,n,k},1,
      typename Epilogue::Params(1.f,0.f),a,b,c,d,
      int64_t(m)*k,int64_t(n)*k,int64_t(m)*n,int64_t(m)*n,k,k,n,n);
    ck(G::can_implement(args));
    ws=std::make_unique<Dev<uint8_t>>(G::get_workspace_size(args));
    ck(g.initialize(args,ws->p,s));
    cudaFuncAttributes attr{};
    ck(cudaFuncGetAttributes(&attr,cutlass::Kernel2<typename G::GemmKernel>));
    std::fprintf(stderr,"tile=%s regs=%d static_smem=%zu dynamic_smem=%zu local_bytes=%zu blocks_per_sm=%d\n",
      label,attr.numRegs,attr.sharedSizeBytes,G::kSharedStorageSize,attr.localSizeBytes,G::maximum_active_blocks());
  }
  void run(cudaStream_t s) override { ck(g.run(s)); }
  const char* name() const override {return label;}
};
void suite(int m,int n,int k,bool time_it=true) {
  const size_t as=size_t(m)*k,bs=size_t(n)*k,ds=size_t(m)*n;
  Dev<fp8> a(as),b(bs); Dev<float> c(ds),d(ds); Stream stream; Event begin,end;
  std::vector<int8_t> ha(as),hb(bs);
  std::vector<fp8> fa(as),fb(bs);
  std::vector<float> poison(ds,65504.f),got(ds),first;
  Prng pa{0x13579bdfu},pb{0x2468ace1u},positions{0xc001beefu};
  for(size_t i=0;i<as;++i){ha[i]=int(pa.next()%9)-4;fa[i]=fp8(int(ha[i]));}
  for(size_t i=0;i<bs;++i){hb[i]=int(pb.next()%9)-4;fb[i]=fp8(int(hb[i]));}
  ck(cudaMemcpy(c.p,poison.data(),ds*sizeof(float),cudaMemcpyHostToDevice));
  std::unique_ptr<Op> ops[]{
    std::make_unique<Tile<64,128>>(m,n,k,a.p,b.p,c.p,d.p,stream.s,"64x128x64-s3"),
    std::make_unique<Tile<128,64>>(m,n,k,a.p,b.p,c.p,d.p,stream.s,"128x64x64-s3"),
    std::make_unique<Tile<128,128>>(m,n,k,a.p,b.p,c.p,d.p,stream.s,"128x128x64-s3")
  };
  // Full-matrix analytical fixture before timing; exact finite FP8 inputs.
  constexpr float p4[]{1,-1,2,-2}, q4[]{1,2,-1,3};
  constexpr float am[]{1,2,-1,-2,0.5f}, bm[]{1,-1,0.5f,2,3};
  constexpr int dot4[]{-9,7,-6,8};
  {
    std::vector<fp8> xa(as),xb(bs);
    for(int i=0;i<m;++i)for(int t=0;t<k;++t) xa[size_t(i)*k+t]=fp8(am[i%5]*p4[t%4]);
    for(int j=0;j<n;++j)for(int t=0;t<k;++t) xb[size_t(j)*k+t]=fp8(bm[j%5]*q4[(t+j)%4]);
    ck(cudaMemcpy(a.p,xa.data(),as*sizeof(fp8),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(b.p,xb.data(),bs*sizeof(fp8),cudaMemcpyHostToDevice));
    for(auto const& op:ops){
      ck(cudaMemsetAsync(d.p,0xff,ds*sizeof(float),stream.s));
      op->run(stream.s); ck(cudaStreamSynchronize(stream.s));
      ck(cudaMemcpy(got.data(),d.p,ds*sizeof(float),cudaMemcpyDeviceToHost));
      for(int i=0;i<m;++i)for(int j=0;j<n;++j)
        if(got[size_t(i)*n+j]!=am[i%5]*bm[j%5]*float((k/4)*dot4[j%4]))
          throw std::runtime_error(std::string("full analytic mismatch: ")+op->name()+
              " row="+std::to_string(i)+" col="+std::to_string(j));
    }
  }
  std::fprintf(stderr,"verified=full_analytical m=%d n=%d k=%d outputs=%zu variants=3\n",m,n,k,ds);
  if(!time_it)return;
  ck(cudaMemcpy(a.p,fa.data(),as*sizeof(fp8),cudaMemcpyHostToDevice));
  ck(cudaMemcpy(b.p,fb.data(),bs*sizeof(fp8),cudaMemcpyHostToDevice));
  std::vector<size_t> check;
  if(ds<=20000) { for(size_t z=0;z<ds;++z)check.push_back(z); }
  else {
    check={0,size_t(n)-1,size_t(m-1)*n,ds-1};
    for(int i=0;i<256;++i){ size_t row=positions.next()%m,col=positions.next()%n; check.push_back(row*n+col); }
  }
  std::vector<int32_t> want;
  for(auto z:check){
    size_t i=z/n,j=z%n; int32_t v=0;
    for(int p=0;p<k;++p) v+=int(ha[i*k+p])*int(hb[j*k+p]);
    want.push_back(v);
  }
  for(auto const& op:ops){
    ck(cudaMemsetAsync(d.p,0xff,ds*sizeof(float),stream.s));
    op->run(stream.s); ck(cudaStreamSynchronize(stream.s));
    ck(cudaMemcpy(got.data(),d.p,ds*sizeof(float),cudaMemcpyDeviceToHost));
    for(size_t j=0;j<check.size();++j) if(got[check[j]]!=float(want[j]))
      throw std::runtime_error(std::string("exact reference mismatch: ")+op->name()+
        " offset="+std::to_string(check[j])+" expected="+std::to_string(want[j])+
        " actual="+std::to_string(got[check[j]]));
    if(first.empty()) first=got;
    else if(got!=first) throw std::runtime_error(std::string("full matrix disagreement: ")+op->name());
    for(int w=0;w<5;++w)op->run(stream.s);
    ck(cudaStreamSynchronize(stream.s));
  }
  std::fprintf(stderr,"verified=%s m=%d n=%d k=%d independent_exact=%zu cross_variant=%zu\n",
    ds<=20000?"full":"sampled",m,n,k,check.size(),ds);
  constexpr int rounds=15, repeats=16;
  for(int t=0;t<rounds;++t) for(int o=0;o<3;++o){
    auto const& op=ops[(t+o)%3];
    ck(cudaEventRecord(begin.e,stream.s));
    for(int r=0;r<repeats;++r)op->run(stream.s);
    ck(cudaEventRecord(end.e,stream.s)); ck(cudaEventSynchronize(end.e));
    float ms=0.; ck(cudaEventElapsedTime(&ms,begin.e,end.e));
    if(!(ms>0)) throw std::runtime_error("zero timing");
    std::printf("%d,%d,%d,%s,%d,%.9g\n",m,n,k,op->name(),t,ms/repeats);
  }
}
int main(int argc,char**argv) {
  try {
    int dev=argc>1?std::stoi(argv[1]):0;
    ck(cudaSetDevice(dev));
    cudaDeviceProp p{}; ck(cudaGetDeviceProperties(&p,dev));
    if(p.major!=8 || p.minor!=9)throw std::runtime_error("requires an SM89 GPU");
    std::fprintf(stderr,"device=%s, SMs=%d\n",p.name,p.multiProcessorCount);
    std::puts("m,n,k,tile,trial,ms");
    suite(80,144,80,false); // Logical tails in M, N and K; not benchmarked.
    suite(80,144,256);
    suite(320,4096,4096); suite(4096,320,4096); suite(2048,2048,4096);
    return 0;
  } catch(std::exception const& e) {std::fprintf(stderr,"FAILED: %s\n",e.what());return 1;}
}
