#include <hip/hip_runtime.h>
#include <stdint.h>
using I=int64_t;
template<int L,int B,bool JOIN>
__global__ void hsread(const uint4*const* host, const uint4* tail,uint4* hot,const I* owner,const bool* first,const int* side,const I* ids,const int* match,uint4* out,const uint4* window,const I* rows){
    int q=blockIdx.y,i=blockIdx.x*(B/L)+threadIdx.x/L,c=threadIdx.x%L;
    constexpr int W=JOIN?2176:2048;
    int lane=owner[q];
    const uint4* ptr=nullptr;
    int target=-1;
    if(lane>=0){
        if(JOIN&&i>=2048)ptr=window+36*rows[q*128+i-2048];
        else{
            int s=side[lane],m=match[q*2048+i];
            I at=ids[q*2048+i];
            if(at>=0&&at<147455)ptr=m>=0?hot+36*((lane*2+s)*2048+m):*host+36*(lane*147456+at);
            else if(at>=147455&&at<148483)ptr=tail+36*(lane*1028+at-147455);
            if(!JOIN&&first[q])target=36*((lane*2+1-s)*2048+i);
        }
    }
    uint4 v[(36+L-1)/L];
    #pragma unroll
    for(int j=0;j<(36+L-1)/L;j++)v[j]=ptr&&c+j*L<36?ptr[c+j*L]:uint4{};
    #pragma unroll
    for(int j=0;j<(36+L-1)/L;j++)if(c+j*L<36){
        out[(q*W+i)*36+c+j*L]=v[j];
        if(!JOIN&&target>=0)hot[target+c+j*L]=v[j];
    }
}
extern "C" int hs_read(int l,int b,int join,int n, const uint4*const* host,const uint4* tail,uint4* hot,const I* owner,const bool* first,const int* side,const I* ids,const int* match,uint4* out,const uint4* window,const I* rows,hipStream_t st){
#define RUN(L,B) if(l==L&&b==B){if(join)hsread<L,B,true><<<dim3(2176*L/B,n),B,0,st>>>(host,tail,hot,owner,first,side,ids,match,out,window,rows);else hsread<L,B,false><<<dim3(2048*L/B,n),B,0,st>>>(host,tail,hot,owner,first,side,ids,match,out,window,rows);return hipGetLastError();}
#define AB(L) RUN(L,64) RUN(L,128) RUN(L,256)
    AB(4) AB(8) AB(16) AB(32)
    return -1;
}
