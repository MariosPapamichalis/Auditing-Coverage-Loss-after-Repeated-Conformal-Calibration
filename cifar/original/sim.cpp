// Matched releases from the original fixed finite evaluation law. Each independent
// pool contains 700 uniformly sampled enrollment rows. Reveal 400-of-700 flags only when a
// cutoff computation queries them; conditional on earlier reveals the next unseen
// row is present with probability (400-already_selected)/(700-already_seen).
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>
#include <omp.h>

namespace {
constexpr int J=5, N=700, T=32;
using I = int32_t;
uint64_t mix(uint64_t x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
struct Random {
    uint64_t a,b;
    Random(uint64_t base,uint64_t index) {
        uint64_t s=mix(base)^mix(index+0xa0761d6478bd642fULL);
        a=mix(s+0x9e3779b97f4a7c15ULL);b=mix(s+2*0x9e3779b97f4a7c15ULL);
    }
    uint64_t next() { // xoroshiro128++ 1.0
        uint64_t z=a+b;
        uint64_t out=((z<<17)|(z>>47))+a;
        b ^= a; a=((a<<49)|(a>>15))^b^(b<<21); b=(b<<28)|(b>>36);
        return out;
    }
    uint32_t take(uint32_t n) {
        // Lemire multiply-high bounded integer with rejection of leftover states.
        uint64_t z=(next()>>32)*n;
        if(uint32_t(z)<n){
            auto low=uint32_t(-n)%n;
            while(uint32_t(z)<low) z=(next()>>32)*n;
        }
        return z>>32;
    }
};
struct Rule { int id,rank,w; };
struct Pool {
    const int size;
    const int *order,*key,*width,*canon;
    std::vector<I> slots, perm;           // source row -> slot of H, or -1
    I top[J][N], prev[J][N];             // ordered indices into H, first position of tie
    std::array<I,N> ids;
    std::array<int,N> seen{};
    std::array<uint8_t,N> included{};
    std::array<int,J> populated,scan;
    int serial=0;
    Pool(int m,const int* ord,const int* key_,const int* w,const int* can)
       :size(m),order(ord),key(key_),width(w),canon(can),slots(m),perm(m) {}
    void grow(int j,int goal) {
        int p=populated[j],g=scan[j];
        const int* sorted=order+j*size;
        while(p<goal) {
            int id=sorted[g++];
            if(slots[id]<0) continue;
            int k=j*size+id;
            top[j][p]=slots[id];
            prev[j][p]=(p && key[k]==key[j*size+ids[top[j][p-1]]])?prev[j][p-1]:p;
            ++p;
        }
        populated[j]=p;scan[j]=g;
    }
    void init(Random &r) {
        std::iota(perm.begin(),perm.end(),I(0));
        std::fill(slots.begin(),slots.end(),I(-1));
        for(int i=0;i<N;i++){
            int k=i+r.take(size-i);
            int row=perm[k];
            perm[k]=perm[i]; // the first i+1 entries will never be sampled again
            ids[i]=row;slots[row]=i;
        }
        populated.fill(0);scan.fill(0);
        for(int j=0;j<J;j++) grow(j,87);
    }
    inline Rule draw(Random &r) {
        ++serial;
        int unseen=N, remaining=400;
        Rule best{-1,0,0};
        for(int j=0;j<J;j++) {
            int count=0, pos=0;
            for(;;pos++) {
                if(pos==populated[j]) grow(j,std::min(N,pos+32));
                int slot=top[j][pos];
                if(seen[slot]!=serial){
                    int take=(int(r.take(unseen))<remaining);
                    --unseen; remaining-=take;
                    seen[slot]=serial;included[slot]=take;
                }
                count+=included[slot];
                if(count==T) break;
            }
            int slot=top[j][pos], raw=j*size+ids[slot];
            int w=width[raw];
            if(best.id<0||w<best.w) best={canon[raw],N-prev[j][pos],w};
        }
        return best;
    }
};
}
// mode=0 produces direct searched bundles; mode=1 produces a bank of independent
// honest candidates on each H. Canonical artifact identities encode only (score,cutoff).
extern "C" void simulate(int n,int size,uint64_t seed,uint64_t offset,int mode,int bank,
    int threads,const int* order,const int* key,const int* width,const int* canon,I* output){
  #pragma omp parallel num_threads(threads)
  {
    Pool pool(size,order,key,width,canon);
    #pragma omp for schedule(static)
    for(int i=0;i<n;i++) {
        Random rng(seed,offset+i);
        pool.init(rng);
        if(mode==1) {
            for(int t=0;t<bank;t++){
                Rule x=pool.draw(rng);
                auto k=(int64_t(i)*bank+t)*2;
                output[k]=x.id;output[k+1]=x.rank;
            }
        } else {
            Rule x{},first{},published{};
            for(int t=0;t<20;t++){
                x=pool.draw(rng);
                if(!t) first=published=x;
                int equal=0,less=0;
                for(int k=0;k<3;k++) {
                    Rule rp=pool.draw(rng);
                    less+=rp.w<x.w;equal+=rp.w==x.w;
                }
                if(!less && (!equal||rng.take(equal+1)==0)){published=x;break;}
            }
            output[4*i]=first.id;output[4*i+1]=first.rank;
            output[4*i+2]=published.id;output[4*i+3]=published.rank;
        }
    }
  }
}
