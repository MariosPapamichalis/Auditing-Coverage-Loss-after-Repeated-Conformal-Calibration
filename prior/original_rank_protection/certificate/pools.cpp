#include <random>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <omp.h>
// Uniform pool via partial Fisher-Yates. Each row uses global 0-based ordinal.
extern "C" void accumulate(int M,int low,int high,int K,int J,int rep,int nt,int seed,
 const int *order,const double *cov,const double *p0,const double *p1,const double center,
 double *hist,double *summary){
 int R=high-low+1; long long H=(long long)M*(K-low+1)*J;
 #pragma omp parallel num_threads(nt)
 {
 int me=omp_get_thread_num(); std::mt19937_64 rng((uint64_t)seed*1000+me);
 std::vector<double> counts(H);
 std::vector<int> deck(M),picked(700); std::vector<unsigned char> active(M,0);
 for(int i=0;i<M;i++)deck[i]=i;
 std::vector<int> rank(R*J);
 double av=0,sq=0;
 #pragma omp for schedule(static)
 for(int b=0;b<rep;b++){
 for(int ii=0;ii<700;ii++){
 // Repeated shuffles of the deck still give independent uniform subsets conditionally.
 int jj=std::uniform_int_distribution<int>(ii,M-1)(rng); std::swap(deck[ii],deck[jj]); active[deck[ii]]=1;
 }
 double mu=center;
 for(int j=0;j<J;j++){
 int rr=700;
 for(int g=M-1;rr>=low;g--){
 if(!active[order[j*M+g]]) continue;
 if(rr<=high){
 rank[j*R+rr-low]=g;
 mu+=p0[rr-low]*(cov[j*M+g]-center)/J;
 }
 rr--;
 }
 }
 double u=mu-center; av+=u; sq+=u*u;
 for(int j=0;j<J;j++)for(int rr=low;rr<=K;rr++){
 int g=rank[j*R+rr-low];
 counts[((long long)j*M+g)*(K-low+1)+rr-low]+=u;
 }
 for(int ii=0;ii<700;ii++)active[deck[ii]]=0;
 }
 #pragma omp critical
 {
 for(long long i=0;i<H;i++)hist[i]+=counts[i];
 summary[0]+=av; summary[1]+=sq;
 }
 }
}
