// Derived from Astra test/rms/rms_v1.cu at 34380e20a6714794202c0079d397b00c1b71b6f2.
// Astra README declares Apache-2.0. Standalone adapter, strides and explicit outputs added for KernelRelay.
#include <cuda_runtime.h>
#include <cstdint>
constexpr int BLOCK_SIZE=256;
__global__ void compute_inv(const float* x,const float* r,float* scratch,int B,int D,int xs,int xc,int rs,float eps){
 int b=blockIdx.x,t=threadIdx.x;if(b>=B)return;float sum=0;
 for(int d=t;d<D;d+=BLOCK_SIZE){float z=x[(int64_t)b*xs+d*xc]+r[(int64_t)b*rs+d];sum+=z*z;}
 __shared__ float sm[BLOCK_SIZE];sm[t]=sum;__syncthreads();
 for(int s=BLOCK_SIZE/2;s;s>>=1){if(t<s)sm[t]+=sm[t+s];__syncthreads();}
 if(!t)scratch[b]=rsqrtf(sm[0]/D+eps);
}
__global__ void apply(const float*x,const float*r,const float*w,float*y,float*aux,const float*scratch,int B,int D,int xs,int xc,int rs,int ys){
 int b=blockIdx.x,t=threadIdx.x;if(b>=B)return;
 for(int d=t;d<D;d+=BLOCK_SIZE){float z=x[(int64_t)b*xs+d*xc]+r[(int64_t)b*rs+d];y[(int64_t)b*ys+d]=z*scratch[b]*w[d];aux[(int64_t)b*ys+d]=z;}
}
extern "C" void launch(const float*x,const float*r,const float*w,float*y,float*aux,float*scratch,int B,int D,int xs,int xc,int rs,int ys,int layout,float eps,cudaStream_t stream){
 compute_inv<<<B,BLOCK_SIZE,0,stream>>>(x,r,scratch,B,D,xs,xc,rs,eps);
 apply<<<B,BLOCK_SIZE,0,stream>>>(x,r,w,y,aux,scratch,B,D,xs,xc,rs,ys);
}
