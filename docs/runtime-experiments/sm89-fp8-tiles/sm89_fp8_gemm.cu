// Isolated synthetic GEMM; no dependency except public CUTLASS 3.9.2 + CUDA 12.8.
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/float8.h>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cstdint>
#include <cstring>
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
using IdentitySwizzle = cg::threadblock::GemmIdentityThreadblockSwizzle<1>;

// One generic GEMM experiment: four-row CTA bands, visited by column within a band.
// The CUTLASS 3.x UniversalParamsBase int named swizzle_log_tile is treated as
// opaque for this functor. Logical grid shape and split-K semantics stay unchanged.
struct GroupedRows4Swizzle : IdentitySwizzle {
  static constexpr int kRows=4;
  static constexpr int kMaxRows=32767;
  static constexpr int kMaxCols=65535;
  CUTLASS_HOST_DEVICE static int get_log_tile(cg::GemmCoord t) {
    return (t.m()<<16) | t.n();
  }
  CUTLASS_HOST_DEVICE static dim3 get_grid_shape(cg::GemmCoord t) {
    return dim3(unsigned(t.m())*unsigned(t.n()),1u,unsigned(t.k()));
  }
  CUTLASS_HOST_DEVICE static cg::GemmCoord map(int id,int z,int packed) {
    const int rows=packed>>16, cols=packed&0xffff;
    const int id_per_band=kRows*cols;
    const int band=id/id_per_band, first=kRows*band;
    const int within=id-band*id_per_band;
    const int remain=rows-first;
    // A shortened last band consumes only its real CTAs, with no padding.
    if(remain>=kRows) return cg::GemmCoord(first+(within&3),within>>2,z);
    return cg::GemmCoord(first+within%remain,within/remain,z);
  }
  CUTLASS_DEVICE static cg::GemmCoord get_tile_offset(int packed) {
    return map(cg::threadblock::RematerializeBlockIdxX(),
               cg::threadblock::RematerializeBlockIdxZ(),packed);
  }
};

void verify_index_map() {
  constexpr int rows_set[]{1,2,3,4,5,6,7,8,9,16,17,31,32,33,63,64,65,257};
  constexpr int cols_set[]{1,2,3,4,7,16,31,32,33,65,257};
  size_t cases=0, tiles=0, partial=0;
  const auto fail=[](){throw std::runtime_error("grouped CTA index permutation mismatch");};
  for(int rows:rows_set)for(int cols:cols_set) {
    const cg::GemmCoord t(rows,cols,1);
    const dim3 grid=GroupedRows4Swizzle::get_grid_shape(t);
    const int packed=GroupedRows4Swizzle::get_log_tile(t);
    if(grid.x!=unsigned(rows*cols)||grid.y!=1u||grid.z!=1u)fail();
    std::vector<uint8_t> seen(size_t(rows)*cols,0);
    int id=0;
    for(int first=0;first<rows;first+=4)for(int col=0;col<cols;++col)
      for(int row=first;row<first+4&&row<rows;++row) {
        const cg::GemmCoord g=GroupedRows4Swizzle::map(id++,0,packed);
        if(g.m()!=row||g.n()!=col||g.k()!=0||seen[size_t(row)*cols+col]++)fail();
      }
    if(id!=rows*cols)fail();
    for(uint8_t count:seen)if(count!=1)fail();
    ++cases;tiles+=size_t(id);partial+=rows%4!=0;
  }
  std::fprintf(stderr,"verified=host_cta_index cases=%zu tiles=%zu partial_bands=%zu\n",cases,tiles,partial);
}

template<class Swizzle> struct Tile final : Op {
  using G=cg::device::GemmUniversal<fp8,RM,fp8,CM,float,RM,float,
    cutlass::arch::OpClassTensorOp,cutlass::arch::Sm89,cg::GemmShape<64,128,64>,
    cg::GemmShape<32,64,64>,cg::GemmShape<16,8,32>,Epilogue,
    Swizzle,3,16,16,cutlass::arch::OpMultiplyAdd>;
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
  if(m<=0||n<=0||k<=0||(m-1)/64+1>GroupedRows4Swizzle::kMaxRows||
      (n-1)/128+1>GroupedRows4Swizzle::kMaxCols)
    throw std::runtime_error("unsupported logical grid for standalone CTA permutation");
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
    std::make_unique<Tile<IdentitySwizzle>>(m,n,k,a.p,b.p,c.p,d.p,stream.s,"identity"),
    std::make_unique<Tile<GroupedRows4Swizzle>>(m,n,k,a.p,b.p,c.p,d.p,stream.s,"m-band-4")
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
      if(first.empty())first=got;
      else if(std::memcmp(got.data(),first.data(),ds*sizeof(float))!=0)
        throw std::runtime_error("analytical fixture bitwise A/B mismatch");
    }
    first.clear();
  }
  std::fprintf(stderr,"verified=full_analytical_bitwise m=%d n=%d k=%d outputs=%zu variants=2\n",m,n,k,ds);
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
    else if(std::memcmp(got.data(),first.data(),ds*sizeof(float))!=0)
      throw std::runtime_error(std::string("random fixture bitwise A/B mismatch: ")+op->name());
  }
  std::fprintf(stderr,"verified=full_bitwise m=%d n=%d k=%d independent_exact=%zu cross_variant=%zu\n",
    m,n,k,check.size(),ds);
  if(!time_it)return;
  for(auto const& op:ops) {
    for(int w=0;w<5;++w)op->run(stream.s);
    ck(cudaStreamSynchronize(stream.s));
  }
  constexpr int rounds=16, repeats=16;
  for(int t=0;t<rounds;++t) for(int o=0;o<2;++o){
    auto const& op=ops[(t+o)%2];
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
    verify_index_map();
    if(argc==2&&std::strcmp(argv[1],"--index-only")==0)return 0;
    int dev=argc>1?std::stoi(argv[1]):0;
    ck(cudaSetDevice(dev));
    cudaDeviceProp p{}; ck(cudaGetDeviceProperties(&p,dev));
    if(p.major!=8 || p.minor!=9)throw std::runtime_error("requires an SM89 GPU");
    std::fprintf(stderr,"device=%s, SMs=%d\n",p.name,p.multiProcessorCount);
    std::puts("m,n,k,schedule,trial,ms");
    suite(80,144,80,false);  // Only a shortened band; logical M/N/K tails.
    suite(304,400,80,false); // One full band plus one row; logical M/N/K tails.
    suite(416,400,80,false); // One full band plus three rows; logical M/N/K tails.
    suite(320,4096,4096); suite(4096,320,4096); suite(2048,2048,4096);
    return 0;
  } catch(std::exception const& e) {std::fprintf(stderr,"FAILED: %s\n",e.what());return 1;}
}
