// Generate a reproducible cross-backend fixture with irregular leaves,
// distant non-neighbors, poisoned padding slots and inherited local terms.
#include "galaxy.hpp"
#include <iostream>
#include <iomanip>
using namespace spiral::galaxy;
template<typename T> void print(const std::vector<T>& a) {
    std::cout<<"[";
    for(std::size_t i=0;i<a.size();i++)std::cout<<(i?",":"")<<a[i];
    std::cout<<"]";
}
int main(){
    const int split[]={0,2,3,6},ofs[]={0,4,8,11},used[]={2,3,2};
    const int link[]={0,1,-1,-1,0,1,2,-1,1,2,-1};
    Row pm[]={{0,0,0,1},{.5f,.25f,0,2},{1.f,-.25f,0,.5f},
              {2.f,.5f,-1.f,3},{2.f,.25f,-.5f,.75f},{2.25f,.25f,-.5f,1}};
    Row inherited[]={{-.01f,.02f,-.2f,0},{0,0,-.125f,.125f},{1,0,0,0},
                     {-.5f,1,.5f,.125f},{-.125f,0,0,.5f},{-.25f,0,.25f,0}};
    auto job=pack({6,3,11,split,ofs,used,link,.25f},pm,inherited);
    auto result=job.cpu();
    std::cout<<std::setprecision(9)<<"{\n  \"src\": ";print(job.src);
    std::cout<<",\n  \"cfg\": ";print(job.cfg);
    std::cout<<",\n  \"expected\": ";print(result);
    std::cout<<",\n  \"tolerance\": 0.00005,\n  \"groups\": 3,\n  \"lanes\": 128\n}\n";
}
