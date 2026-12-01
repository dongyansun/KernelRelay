#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <cstring>
extern "C" void launch(const float*,const float*,const float*,float*,float*,float*,int,int,int,int,int,int,int,float,cudaStream_t);
#define CHECK(x) do{cudaError_t err=(x);if(err!=cudaSuccess){fprintf(stderr,"CUDA %s: %s\n",#x,cudaGetErrorString(err));return 2;}}while(0)
int main(int argc,char**argv){
 if(argc!=11)return 2;
 int family=atoi(argv[1]),B=atoi(argv[2]),D=atoi(argv[3]),xc=atoi(argv[4]);
 int xs=(family==0?D:2*D)*xc+atoi(argv[5]),rs=D+atoi(argv[6]),ys=D+atoi(argv[7]);
 int layout=atoi(argv[8]),seed=atoi(argv[9]),only_validate=atoi(argv[10]);
 const float sentinel=-9876.5f,eps=1e-6f;
 size_t nx=(size_t)B*xs,nr=(size_t)B*rs,ny=(size_t)B*ys;
 std::vector<float> x(nx),r(nr),w(D),y(ny),aux(ny),ry(ny),ra(ny),afterx(nx),afterr(nr),afterw(D);
 float *dx,*dr,*dw,*dy,*da,*scratch;
 CHECK(cudaMalloc(&dx,nx*4));CHECK(cudaMalloc(&dr,nr*4));CHECK(cudaMalloc(&dw,D*4));CHECK(cudaMalloc(&dy,ny*4));CHECK(cudaMalloc(&da,ny*4));CHECK(cudaMalloc(&scratch,B*4));
 cudaStream_t stream;CHECK(cudaStreamCreate(&stream));
 double maxerr=0;int tested=0;
 for(int dist=0;dist<5;dist++){
  std::mt19937 gen(seed+dist*104729);std::uniform_real_distribution<float> rand(-3,3);
  for(auto&v:x)v=rand(gen);for(auto&v:r)v=rand(gen);for(auto&v:w)v=1+rand(gen)*.1f;
  if(dist==1){std::fill(x.begin(),x.end(),0);std::fill(r.begin(),r.end(),0);}
  if(dist==2){for(auto&v:x)v*=.0001f;for(auto&v:r)v*=.0001f;}
  if(dist==3){for(auto&v:x)v*=10;for(auto&v:r)v*=10;}
  if(dist==4 && family==0){for(int b=0;b<B;b++)for(int d=0;d<D;d++)r[(size_t)b*rs+d]=-x[(size_t)b*xs+d*xc];}
  std::fill(y.begin(),y.end(),sentinel);std::fill(aux.begin(),aux.end(),sentinel);std::fill(ry.begin(),ry.end(),sentinel);std::fill(ra.begin(),ra.end(),sentinel);
  for(int b=0;b<B;b++){
   if(family==0){double sum=0;for(int d=0;d<D;d++){float z=x[(size_t)b*xs+d*xc]+r[(size_t)b*rs+d];sum+=(double)z*z;ra[(size_t)b*ys+d]=z;}
    double inv=1/std::sqrt(sum/D+eps);for(int d=0;d<D;d++)ry[(size_t)b*ys+d]=(float)(ra[(size_t)b*ys+d]*inv*w[d]);
   }else{for(int d=0;d<D;d++){int a=layout?2*d:d,g=layout?2*d+1:D+d;double xv=x[(size_t)b*xs+a*xc],gv=x[(size_t)b*xs+g*xc];ry[(size_t)b*ys+d]=(float)(xv/(1+std::exp(-xv))*gv);}}
  }
  CHECK(cudaMemcpy(dx,x.data(),nx*4,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dr,r.data(),nr*4,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dw,w.data(),D*4,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dy,y.data(),ny*4,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(da,aux.data(),ny*4,cudaMemcpyHostToDevice));
  launch(dx,dr,dw,dy,da,scratch,B,D,xs,xc,rs,ys,layout,eps,stream);CHECK(cudaGetLastError());CHECK(cudaStreamSynchronize(stream));
  CHECK(cudaMemcpy(y.data(),dy,ny*4,cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(aux.data(),da,ny*4,cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(afterx.data(),dx,nx*4,cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(afterr.data(),dr,nr*4,cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(afterw.data(),dw,D*4,cudaMemcpyDeviceToHost));
  if(memcmp(x.data(),afterx.data(),nx*4)||memcmp(r.data(),afterr.data(),nr*4)||memcmp(w.data(),afterw.data(),D*4)){printf("{\"correct\":false,\"reason\":\"input mutation\",\"distribution\":%d}\n",dist);return 0;}
  for(size_t i=0;i<ny;i++){
   double err=std::abs((double)y[i]-ry[i]);maxerr=std::max(maxerr,err);double aerr=std::abs((double)aux[i]-ra[i]);
   bool pad=(i%ys)>=(size_t)D;
   if(!std::isfinite(y[i])||!std::isfinite(aux[i])||err>(pad?0:2e-5+2e-4*std::abs(ry[i]))||aerr>((pad||family==1)?0:1e-6+1e-6*std::abs(ra[i]))){printf("{\"correct\":false,\"reason\":\"output or padding mismatch\",\"distribution\":%d,\"index\":%zu,\"actual\":%.8g,\"expected\":%.8g,\"aux_actual\":%.8g,\"aux_expected\":%.8g}\n",dist,i,y[i],ry[i],aux[i],ra[i]);return 0;}
  }tested++;if(only_validate==2)break;
 }
 if(only_validate){printf("{\"correct\":true,\"distributions\":%d,\"max_abs_error\":%.9g}\n",tested,maxerr);return 0;}
 // Last correctness case may be all zero for RMS. Timing uses independent nonzero fixed random inputs.
 std::mt19937 timinggen(12345);std::uniform_real_distribution<float> timingrand(-3,3);for(auto&v:x)v=timingrand(timinggen);for(auto&v:r)v=timingrand(timinggen);
 CHECK(cudaMemcpy(dx,x.data(),nx*4,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dr,r.data(),nr*4,cudaMemcpyHostToDevice));
 for(int j=0;j<20;j++)launch(dx,dr,dw,dy,da,scratch,B,D,xs,xc,rs,ys,layout,eps,stream);CHECK(cudaStreamSynchronize(stream));
 cudaGraph_t graph;cudaGraphExec_t instance;const int inner=128,replays=20;
 CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
 for(int j=0;j<inner;j++)launch(dx,dr,dw,dy,da,scratch,B,D,xs,xc,rs,ys,layout,eps,stream);
 CHECK(cudaStreamEndCapture(stream,&graph));CHECK(cudaGraphInstantiate(&instance,graph,nullptr,nullptr,0));
 cudaEvent_t start,stop;CHECK(cudaEventCreate(&start));CHECK(cudaEventCreate(&stop));
 std::vector<double> samples;
 for(int k=0;k<9;k++){
  CHECK(cudaEventRecord(start,stream));for(int j=0;j<replays;j++)CHECK(cudaGraphLaunch(instance,stream));CHECK(cudaEventRecord(stop,stream));CHECK(cudaEventSynchronize(stop));
  float ms;CHECK(cudaEventElapsedTime(&ms,start,stop));if(k>=2)samples.push_back(ms*1000.0/(inner*replays));
 }
 std::vector<double> sorted=samples;std::sort(sorted.begin(),sorted.end());
 printf("{\"correct\":true,\"distributions\":%d,\"max_abs_error\":%.9g,\"latency_us\":%.9g,\"timing_protocol\":\"CUDA graph warm-cache, 7 samples of 2560 launches\",\"samples_us\":[",tested,maxerr,sorted[3]);
 for(size_t i=0;i<samples.size();i++)printf("%s%.9g",i?",":"",samples[i]);printf("]}\n");
 CHECK(cudaGraphExecDestroy(instance));CHECK(cudaGraphDestroy(graph));CHECK(cudaStreamDestroy(stream));
 cudaFree(dx);cudaFree(dr);cudaFree(dw);cudaFree(dy);cudaFree(da);cudaFree(scratch);
 return 0;
}
