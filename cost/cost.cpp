#include <cmath>
#include <algorithm>
#include <vector>
#include <omp.h>
// Integrate over the exchangeable choice of first attempt for each independent pool.
extern "C" void evaluate(int M,int B,int G,int threads,double pi,double temp,double cap,
                         const double* risk,const double* width,const double* witness_flag,
                         const double* rank_flag,const double* fresh_flag,const double* prices,
                         double* h,double* q,double* out) {
#pragma omp parallel num_threads(threads)
 {
 std::vector<double> wt(B),best_rank(G),best_fresh(G);
#pragma omp for schedule(static)
 for(int m=0;m<M;m++) {
  int b=m*B;
  for(int first=b;first<b+B;first++){
   double peak=0,total=0;
   std::fill(best_rank.begin(),best_rank.end(),0.0);
   std::fill(best_fresh.begin(),best_fresh.end(),0.0);
   for(int i=0;i<B;i++){
    int k=b+i;double d=risk[k]-risk[first];
    bool eligible=width[k]<=width[first];
    wt[i]=eligible && d>=0 && d<=cap ? (1-witness_flag[k])*d : -1e9;
    peak=std::max(peak,wt[i]);
    if(eligible){
     for(int u=0;u<G;u++){
      best_rank[u]=std::max(best_rank[u],pi*d*(1-rank_flag[k])+prices[u]*rank_flag[k]);
      best_fresh[u]=std::max(best_fresh[u],pi*d*(1-fresh_flag[k])+prices[u]*fresh_flag[k]);
     }
    }
   }
   for(double &v:wt){v=std::exp((v-peak)/temp);total+=v;}
   for(int i=0;i<B;i++){int k=b+i;double w=wt[i]/total/B;q[k]+=w;h[k]+=w*(risk[k]-risk[first])*pi;}
   for(int u=0;u<G;u++){out[(m*G+u)*2]+=best_rank[u]/B;out[(m*G+u)*2+1]+=best_fresh[u]/B;}
  }
 }
 }
}
