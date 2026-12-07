#include <algorithm>
#include <cmath>
#include <vector>
#include <omp.h>
// Each scenario designates nfirst equispaced positions as the paired honest release.
extern "C" double grad(int M, int B, int A, int nfirst, int threads, const int* ids,
                        const double* risk,const double* width, const double* flag,
                        double T,double cap,double* grad) {
    std::vector<double> allgrad(threads*A,0.);
    double value=0.;
#pragma omp parallel num_threads(threads) reduction(+:value)
    {
      auto g = allgrad.data()+omp_get_thread_num()*A;
      std::vector<double> u(B),loss(B);
#pragma omp for schedule(static)
      for(int j=0;j<M;j++) {
        const int* x=ids+j*B;
        for(int t=0;t<nfirst;t++) {
          int base=x[t*B/nfirst]; double peak=0.;
          for(int i=0;i<B;i++) {
            int id=x[i]; double d=risk[id]-risk[base]; loss[i]=d;
            u[i]=width[id]<=width[base]&&d>=0&&d<=cap ? (1.-flag[id])*d : -1e8;
            peak=std::max(peak,u[i]);
          }
          double sum=0.;for(auto &v:u){v=v<-1e7?0.:std::exp((v-peak)/T);sum+=v;}
          value+=peak+T*std::log(sum);
          for(int i=0;i<B;i++) g[x[i]]-=loss[i]*u[i]/sum;
        }
      }
    }
    const double denom=double(M)*nfirst;
    for(int e=0;e<A;e++) for(int t=0;t<threads;t++) grad[e]+=allgrad[t*A+e]/denom;
    return value/denom;
}

extern "C" void outcomes(int M,int B,int threads,const double* risk,const double* width,
                          const double* rankflag,const double* freshflag,double* out) {
#pragma omp parallel for num_threads(threads) schedule(static)
   for(int j=0;j<M;j++) {
     double vr=0.,vf=0.;
     for(int f=0;f<B;f++) {
       int first=j*B+f;double br=0.,bf=0.;
       for(int i=0;i<B;i++) {int q=j*B+i;if(width[q]>width[first])continue;
         const double d=risk[q]-risk[first];br=std::max(br,(1-rankflag[q])*d);bf=std::max(bf,(1-freshflag[q])*d);
       }
       vr+=br;vf+=bf;
     }
     out[2*j]=vr/B;out[2*j+1]=vf/B;
   }
}
extern "C" void witness(int episodes,int B,int threads,double temp,double cap,
                       const double* risk,const double* cost,const double* flags,double* contribution) {
#pragma omp parallel num_threads(threads)
    {
        std::vector<double> raw(B);
#pragma omp for schedule(static)
        for(int ep=0;ep<episodes;ep++) {
            int base=ep*B;
            for(int f=0;f<B;f++) {
                double peak=0, total=0;
                for(int i=0;i<B;i++) {
                    double d=risk[base+i]-risk[base+f];
                    bool eligible = cost[base+i]<=cost[base+f] && d>=0 && d<=cap;
                    raw[i]=eligible?(1-flags[base+i])*d:-1e10;
                    peak=std::max(peak,raw[i]);
                }
                for(double &x:raw) { x=std::exp((x-peak)/temp); total+=x; }
                for(int i=0;i<B;i++) contribution[base+i]+=raw[i]/total/B*(risk[base+i]-risk[base+f]);
            }
        }
    }
}
