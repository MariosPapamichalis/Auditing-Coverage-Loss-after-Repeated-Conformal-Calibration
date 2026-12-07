#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
#include <omp.h>

namespace {
using U = uint64_t;
U mix(U x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
struct Rng {
    U a,b;
    Rng(U seed,U index) {
        U state=mix(seed)^mix(index+0xa0761d6478bd642fULL);
        a=mix(state+0x9e3779b97f4a7c15ULL);
        b=mix(state+2*0x9e3779b97f4a7c15ULL);
    }
    U next() {
        U z=a+b, out=((z<<17)|(z>>47))+a;
        b ^= a; a=((a<<49)|(a>>15))^b^(b<<21); b=(b<<28)|(b>>36);
        return out;
    }
    unsigned take(unsigned n) {
        U z=(next()>>32)*n;
        if(unsigned(z)<n) {
            auto cut=unsigned(-n)%n;
            while(unsigned(z)<cut) z=(next()>>32)*n;
        }
        return z>>32;
    }
};
}
extern "C" void bank(int episodes,int M,int J,int N,int n,int k,int B,int shared,
                     uint64_t seed,uint64_t offset,int threads,
                     const int* scores,const double* cost,int* outid,int* outrank) {
#pragma omp parallel num_threads(threads)
    {
        std::vector<int> rows(N),order(J*N),before(J*N),seen(N),take(N),buf(n);
#pragma omp for schedule(static)
        for (int ep=0;ep<episodes;ep++) {
            Rng rng(seed,offset+ep);
            if(shared) {
                for(auto &x:rows) x=rng.take(M);
                for(int j=0;j<J;j++) {
                    int* ord=&order[j*N]; int* prev=&before[j*N];
                    std::iota(ord,ord+N,0);
                    std::sort(ord,ord+N,[&](int a,int b) {
                        int left=scores[rows[a]*J+j],right=scores[rows[b]*J+j];
                        return left!=right?left>right:a<b;
                    });
                    for(int u=0;u<N;u++) {
                        prev[u]=u && scores[rows[ord[u]]*J+j]==scores[rows[ord[u-1]]*J+j] ? prev[u-1] : u;
                    }
                }
                std::fill(seen.begin(),seen.end(),-1);
            }
            for(int t=0;t<B;t++) {
                int art=-1,rank=-1;
                if(shared) {
                    int remaining=n,unseen=N;
                    for(int j=0;j<J;j++) {
                        int count=0,u=0;
                        for(;u<N;u++) {
                            int slot=order[j*N+u];
                            if(seen[slot]!=t) {
                                seen[slot]=t;
                                take[slot]=(int(rng.take(unseen))<remaining);
                                remaining-=take[slot]; --unseen;
                            }
                            count+=take[slot];
                            if(count==n-k+1) break;
                        }
                        int id=scores[rows[order[j*N+u]]*J+j];
                        if(art<0||cost[id]<cost[art]) {
                            art=id; rank=N-before[j*N+u];
                        }
                    }
                } else {
                    // Exchangeable positions allow the first n to be the declared calibration subset.
                    for(int u=0;u<n;u++) rows[u]=rng.take(M);
                    int winner=-1;
                    for(int j=0;j<J;j++) {
                        for(int u=0;u<n;u++) buf[u]=scores[rows[u]*J+j];
                        std::nth_element(buf.begin(),buf.begin()+k-1,buf.end());
                        int id=buf[k-1];
                        if(art<0||cost[id]<cost[art]) {art=id;winner=j;}
                    }
                    rank=0;
                    for(int u=0;u<n;u++) rank+=(scores[rows[u]*J+winner]<=art);
                    for(int u=n;u<N;u++) rank+=(scores[rng.take(M)*J+winner]<=art);
                }
                outid[ep*B+t]=art; outrank[ep*B+t]=rank;
            }
        }
    }
}

// Rao-Blackwellize over the uniform designation of the first element of an
// exchangeable list. Give no weight to a width-ineligible or negative-loss retry.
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
