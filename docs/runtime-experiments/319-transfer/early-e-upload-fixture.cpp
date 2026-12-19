#include <cstddef>
#include <cstdint>
#include <stdexcept>
using std::size_t;
using std::uint8_t;
constexpr int cudaMemcpyHostToDevice=0;
struct Trace {
    int data[20]={};
    size_t end=0;
    bool pending=false;
    constexpr void push(int i) {data[end++]=i;}
    constexpr bool equal(const Trace &other) const {
        if(end!=other.end || pending!=other.pending)return false;
        for(size_t i=0;i<end;++i)if(data[i]!=other.data[i])return false;
        return true;
    }
    constexpr bool hot() const {
        return end==9&&pending&&data[0]==1&&data[1]==2&&data[2]==3&&data[3]==4&&data[4]==5&&data[5]==6&&data[6]==7&&data[7]==8&&data[8]==9;
    }
};
struct Early {
    uint8_t* host;
    unsigned* meta;
    bool default_pending=false;
    int upload=0,uploaded=0;
    constexpr unsigned* row() {return meta;}
};
struct B{uint8_t* p=nullptr;};
struct Q{constexpr void mark(int) {} };
constexpr Trace ref(unsigned m,bool nested,bool reuse_f){
    uint8_t e=0, raw_ar=0;
    unsigned meta_ar=0;
    auto *e_host=&e;
    Early early{&raw_ar,&meta_ar};
    B a{},raw{},rows{};
    Q q64;
    Trace t;
    auto push=[&](int v){t.push(v);};
    uint8_t* macro_storage=&raw_ar;
    const size_t cells=m*4096u;
    struct RawWrap {uint8_t* p;constexpr uint8_t* data()const{return p;}};
    struct MetaWrap {unsigned* p;constexpr unsigned* data()const{return p;}};
    RawWrap hr{macro_storage};
    MetaWrap meta{&meta_ar};
    auto ck=[](int status){if(status)throw status;};
    auto cudaMemcpyAsync=[&](auto* dst,const void* p,size_t n,int,auto x){
        if(dst==a.p&&p==e_host){
            if(!early.default_pending || n!=m*32 || x!=0) return -1;
            push(1);
        }else if(p==early.host){
            if(n!=cells)return -1;
            push(3);
        }else if(p==early.row()){
            if(n!=m*12)return -1;
            push(5);
        }else return -1;
        return 0;
    };
    auto cudaMemcpy=[&](auto*,const void* p,size_t n,int){
        if(p!=e_host||n!=m*32)return -1;
        push(10);return 0;
    };
    auto read_call=[&](auto* dst,size_t item,size_t count,auto){
        if((void*)dst==early.host&&item==1&&count==cells)push(2);
        else if((void*)dst==early.row()&&item==4&&count==m*3)push(4);
        else return size_t(0);
        return count;
    };
    auto cudaEventRecord=[&](int,int){push(6);return 0;};
    auto cudaStreamWaitEvent=[&](auto,int,int){push(8);return 0;};
        auto produce_noise=[&](){
            if(reuse_f){
                early.default_pending=true;
                ck(cudaMemcpyAsync(a.p,e_host,m*32,cudaMemcpyHostToDevice,nullptr));
            }else ck(cudaMemcpy(a.p,e_host,m*32,cudaMemcpyHostToDevice));
            push(7); // Real device computation is not executed by this fixture.
        };
        const bool fastA=(m==1600); // also exercise production path during the original admission
        uint8_t* raw_host=fastA ? early.host : hr.data();
        auto* meta_host=fastA ? early.row() : meta.data();
        // Only L: enqueue the entire raw upload before the potentially
        // blocking E/F cudaMemcpy. This never uses the prior scan's input.
        if(fastA&&!nested)produce_noise();
        if(reuse_f)q64.mark(1);
        if(read_call(raw_host,1,cells,nullptr)!=cells)throw std::runtime_error("quant raw truncated");
        if(reuse_f)q64.mark(2);
        if(fastA)ck(cudaMemcpyAsync(raw.p,raw_host,cells,cudaMemcpyHostToDevice,early.upload));
        if(reuse_f)q64.mark(3);
        if(read_call(meta_host,4,m*3,nullptr)!=m*3)throw std::runtime_error("quant metadata truncated");
        if(reuse_f)q64.mark(4);
        if(fastA) {
            ck(cudaMemcpyAsync(rows.p,meta_host,m*12,cudaMemcpyHostToDevice,early.upload));
            ck(cudaEventRecord(early.uploaded,early.upload));
            if(nested)produce_noise();
            ck(cudaStreamWaitEvent(nullptr,early.uploaded,0));

        }
    push(9);
    t.pending=early.default_pending;return t;
}
constexpr Trace exp(unsigned m,bool nested,bool reuse_f){
    uint8_t e=0, raw_ar=0;
    unsigned meta_ar=0;
    auto *e_host=&e;
    Early early{&raw_ar,&meta_ar};
    B a{},raw{},rows{};
    Q q64;
    Trace t;
    auto push=[&](int v){t.push(v);};
    uint8_t* macro_storage=&raw_ar;
    const size_t cells=m*4096u;
    struct RawWrap {uint8_t* p;constexpr uint8_t* data()const{return p;}};
    struct MetaWrap {unsigned* p;constexpr unsigned* data()const{return p;}};
    RawWrap hr{macro_storage};
    MetaWrap meta{&meta_ar};
    auto ck=[](int status){if(status)throw status;};
    auto cudaMemcpyAsync=[&](auto* dst,const void* p,size_t n,int,auto x){
        if(dst==a.p&&p==e_host){
            if(!early.default_pending || n!=m*32 || x!=0) return -1;
            push(1);
        }else if(p==early.host){
            if(n!=cells)return -1;
            push(3);
        }else if(p==early.row()){
            if(n!=m*12)return -1;
            push(5);
        }else return -1;
        return 0;
    };
    auto cudaMemcpy=[&](auto*,const void* p,size_t n,int){
        if(p!=e_host||n!=m*32)return -1;
        push(10);return 0;
    };
    auto read_call=[&](auto* dst,size_t item,size_t count,auto){
        if((void*)dst==early.host&&item==1&&count==cells)push(2);
        else if((void*)dst==early.row()&&item==4&&count==m*3)push(4);
        else return size_t(0);
        return count;
    };
    auto cudaEventRecord=[&](int,int){push(6);return 0;};
    auto cudaStreamWaitEvent=[&](auto,int,int){push(8);return 0;};
        // The retained E slice is already complete and is disjoint from
        // the pinned raw and row slices. Submit only its existing copy
        // before reading raw; pack still launches in its original order.
        if(reuse_f){
            early.default_pending=true;
            ck(cudaMemcpyAsync(a.p,e_host,m*32,cudaMemcpyHostToDevice,nullptr));
        }
        auto produce_noise=[&](){
            if(!reuse_f) ck(cudaMemcpy(a.p,e_host,m*32,cudaMemcpyHostToDevice));
            push(7); // Real device computation is not executed by this fixture.
        };
        const bool fastA=(m==1600); // also exercise production path during the original admission
        uint8_t* raw_host=fastA ? early.host : hr.data();
        auto* meta_host=fastA ? early.row() : meta.data();
        // Only L: enqueue the entire raw upload before the potentially
        // blocking E/F cudaMemcpy. This never uses the prior scan's input.
        if(fastA&&!nested)produce_noise();
        if(reuse_f)q64.mark(1);
        if(read_call(raw_host,1,cells,nullptr)!=cells)throw std::runtime_error("quant raw truncated");
        if(reuse_f)q64.mark(2);
        if(fastA)ck(cudaMemcpyAsync(raw.p,raw_host,cells,cudaMemcpyHostToDevice,early.upload));
        if(reuse_f)q64.mark(3);
        if(read_call(meta_host,4,m*3,nullptr)!=m*3)throw std::runtime_error("quant metadata truncated");
        if(reuse_f)q64.mark(4);
        if(fastA) {
            ck(cudaMemcpyAsync(rows.p,meta_host,m*12,cudaMemcpyHostToDevice,early.upload));
            ck(cudaEventRecord(early.uploaded,early.upload));
            if(nested)produce_noise();
            ck(cudaStreamWaitEvent(nullptr,early.uploaded,0));

        }
    push(9);
    t.pending=early.default_pending;return t;
}

static_assert(exp(1600,true,true).hot());
static_assert(ref(1600,true,true).data[0]==2);
static_assert(ref(1600,true,true).data[5]==1);
static_assert(exp(1600,true,false).equal(ref(1600,true,false)));
static_assert(exp(1600,false,false).equal(ref(1600,false,false)));
static_assert(exp(10240,false,false).equal(ref(10240,false,false)));
