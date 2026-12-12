#pragma once
struct ResidentJob27{
    std::shared_ptr<Buffer<uint8_t>> a,b;
};
int production_scan21(const std::string& dir,bool cpu,const std::string& results,int selected=-1,const std::string& mode="AUTO",const ResidentJob27* job=nullptr);
#include <functional>
#include <variant>
// Host only. A K lease carries exactly one inline descriptor, never a
// sentinel directory name. Admission, B, L and J remain path-backed.
struct InlineScanK2 final { uint8_t bytes[84u+72u+1u]; };
static_assert(sizeof(InlineScanK2)==157u);
using Batch28=std::vector<std::pair<unsigned,std::variant<std::string,InlineScanK2>>>;
int queue_batch28(const Batch28& batch,const std::map<unsigned,ResidentJob27>& jobs,int dev,const std::string& mode,
    cudaStream_t scan_stream=nullptr, const std::function<void()>& next_a={}, bool direct_samples=false);
