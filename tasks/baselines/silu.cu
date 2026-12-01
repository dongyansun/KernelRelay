// Derived from Astra test/silu/silu_mul_v1.cu at 34380e20a6714794202c0079d397b00c1b71b6f2.
// Astra README declares Apache-2.0. Standalone FP32 adapter and layout argument added for KernelRelay.
#include <cuda_runtime.h>
#include <cstdint>
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif
__global__ void silu_kernel(const float*x,float*y,int B,int D,int xs,int xc,int ys,int layout){
 for(int b=blockIdx.x;b<B;b+=gridDim.x){
  for(int d=threadIdx.x;d<D;d+=blockDim.x){
   int a=layout?2*d:d;int g=layout?2*d+1:D+d;
   float xv=x[(int64_t)b*xs+a*xc],gv=x[(int64_t)b*xs+g*xc];
   y[(int64_t)b*ys+d]=xv/(1.f+expf(-xv))*gv;
  }
 }
}
extern "C" void launch(const float*x,const float*r,const float*w,float*y,float*aux,float*scratch,int B,int D,int xs,int xc,int rs,int ys,int layout,float eps,cudaStream_t stream){
 int blocks=B<256?B:256;
 silu_kernel<<<blocks,BLOCK_SIZE,0,stream>>>(x,y,B,D,xs,xc,ys,layout);
}
