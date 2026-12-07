// Lower and upper probability bounds conditional on blocks of finite reservoir pivots.
// Input races are independent across j,h,g,r. Hypergeometric weights use local ratios.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
struct Pmf {std::array<double,702> w; int lo,hi;};
static void hg(int good,int bad,int n,Pmf &p){
 int M=good+bad;
 n=std::min(n,M);
 int lo=std::max(0,n-bad),hi=std::min(n,good);
 int m=std::clamp(int((n+1.)*(good+1.)/(M+2.)),lo,hi);
 p.w[m]=1.; double sum=1.; p.lo=p.hi=m;
 for(int k=m;k<hi;k++){
  double v=p.w[k]*(double(good-k)*(n-k))/((k+1.)*(bad-n+k+1.));
  if(v<1e-20)break;
  sum+=v;p.w[k+1]=v;p.hi=k+1;
 }
 for(int k=m;k>lo;k--){
  double v=p.w[k]*(double(k)*(bad-n+k))/((good-k+1.)*(n-k+1.));
  if(v<1e-20)break;
  sum+=v;p.w[k-1]=v;p.lo=k-1;
 }
 for(int k=p.lo;k<=p.hi;k++)p.w[k]/=sum;
}
// E[P(first rank > number of enrolled private rows below the outcome)].
// Model the two independent strata by their number of successes and failures.
static double val(int a,int b,int c,int d,int left,int right,int pivot,const double*S,int N){
 Pmf x,y;hg(a,b,left,x);hg(c,d,right,y);
 if(S[std::min(N,x.hi+y.hi+pivot)]>1.-1e-14) return 1.;
 if(S[std::min(N,x.lo+y.lo+pivot)]<1e-14) return 0.;
 double v=0;
 for(int i=x.lo;i<=x.hi;i++){
  double h=0.;int v0=i+pivot;
  for(int j=y.lo;j<=y.hi;j++)h+=y.w[j]*S[j+v0];
  v+=h*x.w[i];
 }
 return v;
}
extern "C" void eval_mask(int M,int N,int T,int stride,int ng,const int*gs,int nr,const int*rs,
                    const int*pre,const int*all,const double*S,double*out,int threads,const uint8_t*mask){
 // pre[i,y] = counts among rows below smallest pivot and at/below largest pivot.
 // pre has four slices for <lo,<hi,<=lo,<=hi. all[y] independent.
 #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
 for(int z=0;z<ng*nr;z++){
  if(!mask[z])continue;
  int i=z/nr, r=rs[z%nr], g=gs[2*i], h=gs[2*i+1];
  const int *sl=pre+4*i*T,*sh=sl+T,*tl=sh+T,*th=tl+T;
  auto f=[&](int y,int high){
   // Number of low-h rows in the left, right and pivot strata.
   int a=sl[y],b=sh[y],c=all[y]-th[y],d=all[y]-tl[y];
   int A=(g-1)-a,B=(h-1)-b,C=(M-h)-c,D=(M-g)-d;
   // All or none of the possible pivots precede y, except for mixed blocks.
   int pmin=(th[y]-sl[y]==h-g+1),pmax=(th[y]-sl[y]>0);
   if(high) return val(a,B,c,D,r-1,N-r,pmin,S,N);  // minimize number below outcome
   return val(b,A,d,C,r-1,N-r,pmax,S,N);
  };
  // A monotone Riemann sum over equal blocks of ordered outcomes.
  double low=0.,high=0.;
  if(g==h && stride==1){
    // Each outcome's kernel is a function of its ranks among the private
    // cases. Equal counts and pivot indicators yield exactly the same value.
    struct Node {int s,e;double top,bottom;};
    std::array<Node,64> stack;
    int size=0; stack[size++]={0,T-1,f(0,0),f(T-1,0)};
    while(size){
      Node u=stack[--size];
      if(u.top-u.bottom<5e-8 || u.s==u.e){
        low+=(u.e-u.s+1)*u.bottom;high+=(u.e-u.s+1)*u.top;continue;
      }
      if(u.e-u.s<14){
        double sum=u.top+u.bottom;
        int prev=u.s;double value=u.top;
        for(int y=u.s+1;y<u.e;y++){
          if(all[y]!=all[prev])value=f(y,0);
          sum+=value;prev=y;
        }
        low+=sum;high+=sum;continue;
      }
      int m=(u.s+u.e)/2;
      double v=f(m,0);
      stack[size++]={u.s,m,u.top,v};
      stack[size++]={m+1,u.e,all[m]==all[m+1]?v:f(m+1,0),u.bottom};
    }
    out[2*z]=low/T;out[2*z+1]=high/T;
    continue;
  }
  // Adaptive monotone quadrature. Flat tails require very few evaluations.
  auto integrate=[&](auto&& self,int s,int e,double lower,double upper)->void{
    if(e-s<=stride || upper-lower < 5e-7){
       low+=(e-s)*lower; high+=(e-s)*upper; return;
    }
    int m=(s+e)/2;
    self(self,s,m,f(m-1,0),upper); self(self,m,e,lower,f(m,1));
  };
  integrate(integrate,0,T,f(T-1,0),f(0,1));
  out[2*z]=low/T;out[2*z+1]=high/T;
 }
}
