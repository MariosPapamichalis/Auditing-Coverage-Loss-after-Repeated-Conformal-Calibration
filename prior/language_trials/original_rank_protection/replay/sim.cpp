#include <random>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstddef>

extern "C" void simulate(uint64_t seed, int reps, int m, const int *pop, const double *rank_p, const double *gate, uint16_t *out){
    static constexpr int N=700, k=361, nr=301;
    std::mt19937_64 rng(seed);
    std::discrete_distribution<int> ranks(rank_p,rank_p+nr);
    std::vector<double> gp(nr);
    for(int i=0;i<nr;++i) gp[i]=rank_p[i]*gate[i];
    std::discrete_distribution<int> qualified(gp.begin(),gp.end());
    std::uniform_real_distribution<double> u(0,1);
    std::uniform_int_distribution<int> scores(0,4);
    std::vector<int> perm(m), buf(N);
    for(int i=0;i<m;++i) perm[i]=i;
    const double prob_second=1.0-std::pow(.75,19);
    for(int rep=0;rep<reps;++rep){
        for(int a=0;a<N;++a){
            std::uniform_int_distribution<int> pick(a,m-1);
            std::swap(perm[a],perm[pick(rng)]);
        }
        const int r_first=ranks(rng), s_first=scores(rng);
        const auto order=[&](int s,int r)->uint16_t{
            for(int i=0;i<N;++i) buf[i]=pop[perm[i]*5+s];
            const int ix=r+k-1;
            std::nth_element(buf.begin(),buf.begin()+ix,buf.end());
            return buf[ix];
        };
        uint16_t g_first=order(s_first,r_first);
        int r_last=r_first,s_last=s_first;
        uint16_t g_last=g_first;
        if(u(rng)>=gate[r_first] && u(rng)<prob_second){
            r_last=qualified(rng);s_last=scores(rng);g_last=order(s_last,r_last);
        }
        out[rep*6+0]=s_first;out[rep*6+1]=g_first;out[rep*6+2]=r_first;
        out[rep*6+3]=s_last;out[rep*6+4]=g_last;out[rep*6+5]=r_last;
    }
}
