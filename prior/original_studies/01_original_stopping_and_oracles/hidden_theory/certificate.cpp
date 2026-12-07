#include <array>
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
// Output canonical (score,cutoff) ID, its original-pool inclusive rank, and gate.
extern "C" void witnesses(std::uint64_t seed, int blocks, int N, const int *ids,
                          const double *width, int *answers, short *ranks, unsigned char *good) {
  std::mt19937_64 rng(seed);
  std::vector<int> rows(N);std::iota(rows.begin(), rows.end(), 0);
  std::array<int,700> partial{}, omit{}, selected{};
  std::array<std::array<int,700>,5> ordered{}, localrank{};
  std::array<int,200> entry{};
  std::array<double,200> releasewidth{};
  std::array<std::uint64_t,200> ties{};
  std::iota(partial.begin(), partial.end(),0);
  for (int h=0;h<blocks;++h) {
    for (int i=0;i<700;i++) {std::uniform_int_distribution<int> U(i,N-1);std::swap(rows[i],rows[U(rng)]);selected[i]=rows[i];}
    for(int j=0;j<5;j++) {
      auto &a=ordered[j]; std::iota(a.begin(),a.end(),0);
      std::sort(a.begin(),a.end(),[&](int x,int y){return ids[5*selected[x]+j]>ids[5*selected[y]+j];});
      int last=-1, rank=0;
      for(int k=0;k<700;k++){int v=ids[5*selected[a[k]]+j];if(v!=last){last=v;rank=700-k;} localrank[j][a[k]]=rank;}
    }
    omit.fill(0);
    for(int t=0;t<200;t++) {
      for(int k=0;k<300;k++){std::uniform_int_distribution<int> U(k,699); std::swap(partial[k],partial[U(rng)]);omit[partial[k]]=t+1;}
      double best=1e99;int winner=-1,chosen=-1;
      for (int j=0;j<5;j++) {
        int seen=0;
        for(int a:ordered[j]) if(omit[a]!=t+1 && ++seen==40) {
          double w=width[5*selected[a]+j];
          if(w<best){best=w;winner=j;chosen=a;}
          break;
        }
      }
      int pos=h*200+t;
      answers[pos]=ids[5*selected[chosen]+winner];
      ranks[pos]=localrank[winner][chosen];releasewidth[t]=best;ties[t]=rng();entry[t]=t;
    }
    std::nth_element(entry.begin(),entry.begin()+50,entry.end(),[&](int x,int y){
      return releasewidth[x]<releasewidth[y] || (releasewidth[x]==releasewidth[y] && ties[x]<ties[y]);
    });
    for(int k=0;k<200;k++) good[h*200+entry[k]]=(k<50);
  }
}
