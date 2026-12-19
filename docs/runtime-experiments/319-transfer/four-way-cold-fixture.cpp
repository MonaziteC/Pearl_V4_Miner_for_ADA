#include <cstddef>
using std::size_t;
struct B { int* p=nullptr; };
struct G { int data[4]={}; unsigned count=0; bool ok=false;
    constexpr void put(int i) {data[count++]=i;}
};
constexpr int cudaMemcpyDeviceToDevice=0;
constexpr G go_control(){
    int a=0,b=0;
    B quant{&a}, resident{&b};
    B* store=nullptr;
    constexpr size_t m=10240,n=4096,cells=m*n;
    G g;
    auto ck=[](int r){if(r!=0)throw r;};
    auto fakeQuant=[&](auto p,size_t argm,size_t argn) {
        if(argm!=m || argn!=n)throw 42;
        if(p==quant.p)g.put(1); else if(p==resident.p)g.put(3); else throw 43;
        *p=777;
    };
    auto allocation=[&](size_t size) {
        if(size!=cells)throw 44;
        g.put(2);
        return &resident;
    };
    [[maybe_unused]] auto cudaMemcpyAsync=[&](int* dst,const int* src,size_t size,int direction) {
        if(dst!=resident.p||src!=quant.p||size!=cells||direction!=cudaMemcpyDeviceToDevice)return -1;
        g.put(4);*dst=*src;return 0;
    };
    auto cudaGetLastError=[](){return 0;};
            fakeQuant(quant.p,m,n);ck(cudaGetLastError());
            store=allocation(cells);
            ck(cudaMemcpyAsync(store->p,quant.p,cells,cudaMemcpyDeviceToDevice));

    g.ok=store==&resident&&*store->p==777;
    return g;
}
constexpr G go_early(){
    int a=0,b=0;
    B quant{&a}, resident{&b};
    B* store=nullptr;
    constexpr size_t m=10240,n=4096,cells=m*n;
    G g;
    auto ck=[](int r){if(r!=0)throw r;};
    auto fakeQuant=[&](auto p,size_t argm,size_t argn) {
        if(argm!=m || argn!=n)throw 42;
        if(p==quant.p)g.put(1); else if(p==resident.p)g.put(3); else throw 43;
        *p=777;
    };
    auto allocation=[&](size_t size) {
        if(size!=cells)throw 44;
        g.put(2);
        return &resident;
    };
    [[maybe_unused]] auto cudaMemcpyAsync=[&](int* dst,const int* src,size_t size,int direction) {
        if(dst!=resident.p||src!=quant.p||size!=cells||direction!=cudaMemcpyDeviceToDevice)return -1;
        g.put(4);*dst=*src;return 0;
    };
    auto cudaGetLastError=[](){return 0;};
            fakeQuant(quant.p,m,n);ck(cudaGetLastError());
            store=allocation(cells);
            ck(cudaMemcpyAsync(store->p,quant.p,cells,cudaMemcpyDeviceToDevice));

    g.ok=store==&resident&&*store->p==777;
    return g;
}
constexpr G go_cold(){
    int a=0,b=0;
    B quant{&a}, resident{&b};
    B* store=nullptr;
    constexpr size_t m=10240,n=4096,cells=m*n;
    G g;
    auto ck=[](int r){if(r!=0)throw r;};
    auto fakeQuant=[&](auto p,size_t argm,size_t argn) {
        if(argm!=m || argn!=n)throw 42;
        if(p==quant.p)g.put(1); else if(p==resident.p)g.put(3); else throw 43;
        *p=777;
    };
    auto allocation=[&](size_t size) {
        if(size!=cells)throw 44;
        g.put(2);
        return &resident;
    };
    [[maybe_unused]] auto cudaMemcpyAsync=[&](int* dst,const int* src,size_t size,int direction) {
        if(dst!=resident.p||src!=quant.p||size!=cells||direction!=cudaMemcpyDeviceToDevice)return -1;
        g.put(4);*dst=*src;return 0;
    };
    auto cudaGetLastError=[](){return 0;};
            store=allocation(cells);
            fakeQuant(store->p,m,n);ck(cudaGetLastError());

    g.ok=store==&resident&&*store->p==777;
    return g;
}
constexpr G go_both(){
    int a=0,b=0;
    B quant{&a}, resident{&b};
    B* store=nullptr;
    constexpr size_t m=10240,n=4096,cells=m*n;
    G g;
    auto ck=[](int r){if(r!=0)throw r;};
    auto fakeQuant=[&](auto p,size_t argm,size_t argn) {
        if(argm!=m || argn!=n)throw 42;
        if(p==quant.p)g.put(1); else if(p==resident.p)g.put(3); else throw 43;
        *p=777;
    };
    auto allocation=[&](size_t size) {
        if(size!=cells)throw 44;
        g.put(2);
        return &resident;
    };
    [[maybe_unused]] auto cudaMemcpyAsync=[&](int* dst,const int* src,size_t size,int direction) {
        if(dst!=resident.p||src!=quant.p||size!=cells||direction!=cudaMemcpyDeviceToDevice)return -1;
        g.put(4);*dst=*src;return 0;
    };
    auto cudaGetLastError=[](){return 0;};
            store=allocation(cells);
            fakeQuant(store->p,m,n);ck(cudaGetLastError());

    g.ok=store==&resident&&*store->p==777;
    return g;
}
constexpr bool compare(G g,bool candidate){
    if(!g.ok)return false;
    if(candidate) return g.count==2&&g.data[0]==2&&g.data[1]==3;
    return g.count==3&&g.data[0]==1&&g.data[1]==2&&g.data[2]==4;
}
static_assert(compare(go_control(),false));
static_assert(compare(go_early(),false));
static_assert(compare(go_cold(),true));
static_assert(compare(go_both(),true));
