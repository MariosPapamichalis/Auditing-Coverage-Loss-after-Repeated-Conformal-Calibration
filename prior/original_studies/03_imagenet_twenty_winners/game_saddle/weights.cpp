#include <algorithm>
#include <cmath>
#include <vector>
#include <numeric>
#include <omp.h>

extern "C" void weights(int n,int m,int ng,int nt,const int* grade,const double* key,const double* phi,
    const double* proxy,const double* outcome,const double* pr,const double* centers,double pivot,
    double nu,const double* width,double* q,double* h){
#pragma omp parallel for num_threads(nt) schedule(static)
 for(int b=0;b<n;b++) {
  std::vector<int> idx(m);std::vector<double> value(m);
  const int off=b*m;
  for(int g=0;g<ng;g++){
   int available=0;
   for(int i=0;i<m;i++)available+=grade[off+i]==g;
   if(!available)continue;
   for(int i=0;i<m;i++){
    int k=off+i;
    value[i]=(centers[g]-proxy[k]-pivot)*(1.-phi[k])-nu*width[k]+key[k];
    idx[i]=i;
   }
   std::stable_sort(idx.begin(),idx.end(),[&](int x,int y){return value[x]>value[y];});
   int count=0;double cum=0.;
   for(int j=m-1;j>=0;j--){
    int i=off+idx[j];
    int matches=(grade[i]==g),remain=m-j-1;
    if(pr[j]>0){
      double w=pr[j]*(19./20)/remain;
      q[i]+=w*count+pr[j]*matches/20;
      h[i]+=w*(cum-count*outcome[i]);
    }
    if(matches){count++;cum+=outcome[i];}
   }
  }
 }
}
