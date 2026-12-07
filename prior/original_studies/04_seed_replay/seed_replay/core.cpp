// Seed-registered production, independent full-subset replay, and retrospective rank counting.
// The matched-replay reader reproduces the original conditional inclusion ordering so that
// previously published simulation streams can be audited without changing a single candidate.
#include "../imagenet_transfer/sim.cpp"

namespace {
Rule explicit_draw(Pool &p, Random &r) {
    std::array<int,N> perm;
    std::array<uint8_t,N> member{};
    std::iota(perm.begin(),perm.end(),0);
    for (int i=0;i<400;i++) {
        int k=i+r.take(N-i);
        member[perm[k]]=1;
        perm[k]=perm[i];
    }
    Rule best{-1,0,0};
    for(int j=0;j<J;j++){
        int count=0,pos=0;
        for(;;++pos){
            if(pos==p.populated[j])p.grow(j,std::min(N,pos+32));
            if((count+=member[p.top[j][pos]])==T)break;
        }
        int raw=j*p.size+p.ids[p.top[j][pos]],w=p.width[raw];
        if(best.id<0||w<best.w)best={p.canon[raw],N-p.prev[j][pos],w};
    }
    return best;
}
}
extern "C" void recorded(int n,int size,uint64_t seed,uint64_t offset,int draws,int threads,
        int explicit_seed,const int* order,const int* key,const int* width,const int* canon,
        int* out,int* reg,uint64_t* seedlog){
#pragma omp parallel num_threads(threads)
    {
        Pool p(size,order,key,width,canon);
#pragma omp for schedule(static)
        for(int i=0;i<n;i++){
            Random stream(seed,offset+i);
            p.init(stream);
            std::copy(p.ids.begin(),p.ids.end(),reg+int64_t(i)*N);
            for(int t=0;t<draws;t++){
                Random child(0,0);
                if(explicit_seed) {
                    child.a=stream.next(); child.b=stream.next();
                }
                Random &r=explicit_seed?child:stream;
                if(!t){seedlog[int64_t(i)*2]=r.a;seedlog[int64_t(i)*2+1]=r.b;}
                Rule x=explicit_seed?explicit_draw(p,r):p.draw(r);
                int64_t at=(int64_t(i)*draws+t)*2;
                out[at]=x.id;out[at+1]=x.rank;
            }
        }
    }
}

extern "C" void independent_verify(int n,int size,int threads,int explicit_seed,int compute_rank,
        const int* order,const int* key,const int* width,const int* canon,
        const int* reg,const uint64_t* seeds,int* out){
#pragma omp parallel num_threads(threads)
    {
        std::vector<int> slots(size,-1);
        std::array<int8_t,N> member{};
        std::array<int,400> selected{};
        std::array<int,N> perm{};
        std::array<int,400> vals{};
#pragma omp for schedule(static)
        for(int i=0;i<n;i++){
            const int* rows=reg+int64_t(i)*N;
            Random r(0,0);
            r.a=seeds[2LL*i];r.b=seeds[2LL*i+1];
            if(explicit_seed){
                // Full valid Fisher-Yates swaps agree with the producer's lazy permutation version.
                std::iota(perm.begin(),perm.end(),0);
                for(int j=0;j<400;j++){
                    unsigned k=j+r.take(N-j);
                    std::swap(perm[j],perm[k]);
                    selected[j]=rows[perm[j]];
                }
            } else {
                // Reconstruct the uniquely specified first 400-of-700 sample from its start state.
                // A case first queried by more than one score gets precisely one membership draw.
                for(int s=0;s<N;s++)slots[rows[s]]=s;
                member.fill(-1);
                int unknown=N,remaining=400,used=0;
                auto reveal=[&](int slot)->int {
                    if(member[slot]<0){
                        member[slot]=int(r.take(unknown))<remaining;
                        --unknown;
                        if(member[slot]){selected[used++]=rows[slot];--remaining;}
                    }
                    return member[slot];
                };
                for(int j=0;j<J;j++){
                    int covered=0;
                    for(int g=0;covered<T;g++){
                        const int s=slots[order[j*size+g]];
                        if(s>=0)covered+=reveal(s);
                    }
                }
                // Complete the unqueried part. This completion never enters the producer's next draw.
                for(int s=0;s<N;s++)if(member[s]<0)reveal(s);
                for(int s=0;s<N;s++)slots[rows[s]]=-1;
            }

            // Evaluate each independent order statistic from the full recovered subset, including ties.
            // This implementation does not call Pool::draw, grow, or the producer's threshold scan.
            int best=-1,bw=0,threshold=0;
            for(int j=0;j<J;j++){
                for(int k=0;k<400;k++)vals[k]=key[j*size+selected[k]];
                std::nth_element(vals.begin(),vals.begin()+360,vals.end());
                int q=vals[360],k=0;
                while(key[j*size+selected[k]]!=q)k++;
                int raw=j*size+selected[k],w=width[raw];
                if(best<0||w<bw){best=canon[raw];bw=w;threshold=q;}
            }
            int rank=-1;
            if(compute_rank){
                rank=0;
                const int* keys=key+(best/size)*size;
                for(int k=0;k<N;k++)rank+=keys[rows[k]]<=threshold;
            }
            out[2LL*i]=best;out[2LL*i+1]=rank;
        }
    }
}
extern "C" void count_rank(int n,int size,int threads,const int* key,const int* rows,
                           const int* candidate,int* out){
#pragma omp parallel for schedule(static) num_threads(threads)
    for(int i=0;i<n;i++){
        const int id=candidate[i],threshold=key[id];
        const int* rule=key+(id/size)*size;
        const int* pool=rows+int64_t(i)*N;
        int rank=0;
        for(int j=0;j<N;j++)rank+=rule[pool[j]]<=threshold;
        out[i]=rank;
    }
}
