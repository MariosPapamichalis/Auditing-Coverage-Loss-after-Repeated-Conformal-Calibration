// Upper-bounding experiment: give a hypothetical auditor the whole 400-row calibration subset.
// Posterior completions average over the 300 unknown original rows, optionally at fixed R.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using Word = std::uint64_t;
using Mask = std::array<Word,11>;
using ScoreMasks = std::array<Mask,10>;
using RNG = std::mt19937_64;
static inline void draw_prefix(std::vector<int> &rows,int size, RNG &rng) {
    for (int i=0;i<size;i++) {
        int j=std::uniform_int_distribution<int>(i,rows.size()-1)(rng);
        std::swap(rows[i],rows[j]);
    }
}
static inline void insert_row(ScoreMasks &codes,int pos,unsigned bits) {
    Word flag=Word(1)<<(pos%64);
    while(bits) {
        auto k=__builtin_ctz(bits); bits &= bits-1;
        codes[k][pos/64] |= flag;
    }
}
static inline int cnt(const Mask&a,const Mask&b) {
    unsigned n=0;
    for (int i=0;i<11;i++) n+=__builtin_popcountll(a[i]&b[i]);
    return n;
}
static inline double choose(int n, int k) {
    if (n<k) return 0;
    if (k==0) return 1;
    if (k==1) return n;
    if (k==2) return n*(n-1.)*.5;
    return n*(n-1.)*(n-2.)/6.;
}
// A candidate qualifies if it ranks first among itself and 3 honest replays.
// Average over uniformly sampled triples without replacement among a larger
// i.i.d. bank; ties are uniformly ranked among m+1 equal widths. The resulting
// probability has exactly the expected qualification of three independent replays.
static inline double min_of_four(int less,int equal,int J) {
    const int greater=J-less-equal;
    double n=0;
    for (int m=0;m<=3;m++)
        n+=choose(equal,m)*choose(greater,3-m)/(m+1.);
    return n/choose(J,3);
}
extern "C" void posterior(Word seed,int n,const double*s,const double*w,int trials,int K,int J,double*out,double*meta) {
    RNG rng(seed);
    std::vector<int> perm(n),pool(700);
    for (int i=0;i<n;i++) perm[i]=i;
    for (int i=0;i<700;i++) pool[i]=i;
    std::vector<Mask> masks(J);
    for(int o=0;o<trials;o++) {
        // Independent uniforms conditional on the past even when shuffle state is reused.
        draw_prefix(perm,400,rng);
        int chosen=-1; double width=1e100,cut=0;
        int subs[400];
        for(int j=0;j<5;j++){
            std::copy(perm.begin(),perm.begin()+400,subs);
            std::nth_element(subs,subs+360,subs+400,[&](int a,int b){return s[5*a+j]<s[5*b+j];});
            int row=subs[360];
            if (w[5*row+j]<width) {chosen=j;width=w[5*row+j];cut=s[5*row+j];}
        }
        std::vector<unsigned> code(n);
        for(int i=0;i<n;i++) for(int j=0;j<5;j++){
            if(w[5*i+j]>=width) code[i] |= (1u<<(2*j));
            if(w[5*i+j]>width) code[i] |= (1u<<(2*j+1));
        }
        ScoreMasks base{};
        for(int i=0;i<400;i++) insert_row(base,i,code[perm[i]]);
        std::vector<int> rest(perm.begin()+400,perm.end()), hits,misses;
        for(int i:rest) (s[5*i+chosen]<=cut?hits:misses).push_back(i);
        draw_prefix(rest,300,rng);
        int h=0;for(int i=0;i<300;i++) if(s[5*rest[i]+chosen]<=cut) h++;
        // Common independent reference-subset designs across the K hypothetical
        // completions lower compute cost. Conditional unbiasedness suffices for Jensen.
        for(auto& m:masks) {m={};draw_prefix(pool,300,rng);
            for(int i=300;i<700;i++){int z=pool[i];m[z/64]|=Word(1)<<(z%64);}}
        int r0=0; for(int i=0;i<400;i++) r0+=s[5*perm[i]+chosen]<=cut;
        meta[4*o]=chosen;meta[4*o+1]=cut;meta[4*o+2]=width;meta[4*o+3]=h+r0;
        for(int arm=0;arm<2;arm++){
            double quarter=0,half=0;
            for(int k=0;k<K;k++){
                ScoreMasks codes=base;
                if(arm==0) {draw_prefix(rest,300,rng);
                    for(int i=0;i<300;i++) insert_row(codes,400+i,code[rest[i]]);}
                else{
                    // Shuffle the two conditioned strata together before applying shared masks.
                    // If rows are arranged by stratum the reference masks are still unbiased,
                    // yet the random interleaving avoids correlation with their positions.
                    draw_prefix(hits,h,rng);draw_prefix(misses,300-h,rng);
                    std::array<int,300> rem;
                    std::copy_n(hits.begin(),h,rem.begin());
                    std::copy_n(misses.begin(),300-h,rem.begin()+h);
                    std::shuffle(rem.begin(),rem.end(),rng);
                    for(int i=0;i<300;i++)insert_row(codes,400+i,code[rem[i]]);
                }
                int less=0,equal=0;
                for(auto& m:masks){
                    // For the 361st of 400, fewer than 40 scores at/above w means strict width < w.
                    bool lower=false,tie=false;
                    for(int j=0;j<5;j++){
                        if(cnt(m,codes[j*2])<40){lower=true;break;}
                        if(!tie && cnt(m,codes[j*2+1])<40)tie=true;
                    }
                    if(lower)less++;else if(tie)equal++;
                }
                quarter+=min_of_four(less,equal,J);
                // Reserved column unused for this one-gate study.
            }
            out[4*o+arm*2]=quarter/K;out[4*o+arm*2+1]=half/K;
        }
    }
}
