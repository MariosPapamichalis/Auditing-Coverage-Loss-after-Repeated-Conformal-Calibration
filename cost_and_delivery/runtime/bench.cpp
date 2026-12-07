#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sched.h>
#include <stdexcept>
#include <vector>
using std::array;
using std::vector;
struct Artifact { int family, cutoff; };
struct Result { double width, risk; int rank; };
struct Table { vector<int> score; vector<double> width, risk; int rows; };
using Clock = uint64_t;
Clock now() { timespec t; if (clock_gettime(CLOCK_MONOTONIC_RAW,&t)) throw std::runtime_error("clock"); return 1000000000ULL*t.tv_sec+t.tv_nsec; }
void pin() {
    cpu_set_t cpus; if(sched_getaffinity(0,sizeof(cpus),&cpus))throw std::runtime_error("affinity query");
    for(int c=CPU_SETSIZE-1;c>=0;--c)if(CPU_ISSET(c,&cpus)) {
        CPU_ZERO(&cpus); CPU_SET(c,&cpus);
        if(sched_setaffinity(0,sizeof(cpus),&cpus))throw std::runtime_error("CPU pin"); std::cerr<<"cpu="<<sched_getcpu()<<"\n";return;
    }
    throw std::runtime_error("No eligible CPU");
}
template<class T> void read_values(std::ifstream& in,T* dest,size_t count){
    if(!in.read(reinterpret_cast<char*>(dest),count*sizeof(T)))throw std::runtime_error("short input");
}
Table load(const char* path){
    std::ifstream in(path,std::ios::binary);int rows,columns,cells;
    read_values(in,&rows,1);read_values(in,&columns,1);read_values(in,&cells,1);
    if(rows<2||columns!=5||cells<1)throw std::runtime_error("shape");
    Table t;t.rows=rows;t.score.resize(5*rows);t.risk.resize(cells);t.width.resize(cells);
    read_values(in,t.score.data(),t.score.size());read_values(in,t.width.data(),cells);read_values(in,t.risk.data(),cells);
    for(int i:t.score)if(i<0||i>=cells)throw std::runtime_error("bad cell");
    return t;
}
struct Queries { vector<int> pools; vector<Artifact> submissions; int N; };
void prepare(Queries& q,const Table& t,int n,int k,std::mt19937_64& rng) {
    std::uniform_int_distribution<int> draw(0,t.rows-1);vector<int> col(n);
    for(size_t j=0;j<q.submissions.size();j++){
        int* pool=q.pools.data()+j*q.N*5;
        for(int s=0;s<q.N;s++){int idx=draw(rng);std::copy_n(&t.score[5*idx],5,pool+5*s);}
        double best=std::numeric_limits<double>::infinity();Artifact chosen={-1,-1};
        for(int fam=0;fam<5;fam++){
            for(int i=0;i<n;i++)col[i]=pool[5*i+fam];
            std::nth_element(col.begin(),col.begin()+k-1,col.end());
            int u=col[k-1];
            if(t.width[u]<best){best=t.width[u];chosen={fam,u};}
        }
        q.submissions[j]=chosen;
    }
}
// All three paths return both public artifact metadata fields.
__attribute__((noinline)) Result operation(int method,const int* pool,int n,Artifact a,const Table& t,int* work){
    int rank=-1;
    if(method==1){rank=0;for(int i=0;i<n;i++)rank+=pool[5*i+a.family]<=a.cutoff;}
    if(method==2){for(int i=0;i<n;i++)work[i]=pool[5*i+a.family];std::sort(work,work+n);rank=std::upper_bound(work,work+n,a.cutoff)-work;}
    return {t.width[a.cutoff],t.risk[a.cutoff],rank};
}
void test(const Table& t) {
    array<int,40> p; p.fill(1);p[1]=0;p[6]=2;array<int,8> work;
    for(int j:{0,1,3})for(int k:{0,1,2}){
        Result x=operation(1,p.data(),8,{j,k},t,work.data()),y=operation(2,p.data(),8,{j,k},t,work.data());
        int ref=0;for(int i=0;i<8;i++){int v=p[i*5+j];if(v<k||v==k)ref++;}
        if(x.rank!=ref||y.rank!=ref)throw std::runtime_error("tie validation");
    }
}
int main(int argc,char**argv){
    if(argc!=6)return 1;
    pin();Table t=load(argv[1]);int N=std::stoi(argv[2]),n=std::stoi(argv[3]),k=std::stoi(argv[4]);std::ofstream out(argv[5],std::ios::binary);
    test(t);constexpr int blocks=128,nb=256;
    Queries q={vector<int>(nb*N*5),vector<Artifact>(nb),N};
    std::array<std::array<int,3>,6> orders;std::array<int,3> a={0,1,2};int i=0;
    do{orders[i++]=a;}while(std::next_permutation(a.begin(),a.end()));
    std::mt19937_64 rng(4541211+N);vector<int> tmp(N);double digest=0;vector<std::array<int64_t,3>> single(nb);vector<int> order_idx(nb);
    std::array<size_t,5> families{};std::array<Clock,3> btime{};
    for(int b=-8;b<blocks;b++){
        prepare(q,t,n,k,rng);
        for(int j=0;j<nb;j++)order_idx[j]=(j+b+8)%6;
        std::shuffle(order_idx.begin(),order_idx.end(),rng);
        for(int j=0;j<nb;j++){
            const int *pool=q.pools.data()+j*N*5;Artifact sub=q.submissions[j];
            if(b>=0)families[sub.family]++;
            int results[3];
            for(int m:orders[order_idx[j]]){
                auto t0=now();Result r=operation(m,pool,N,sub,t,tmp.data());auto t1=now();
                single[j][m]=static_cast<int64_t>(t1-t0);results[m]=r.rank;digest+=r.width+r.risk+r.rank;
            }
            if(results[1]!=results[2]||results[1]<k)throw std::runtime_error("wrong inclusive rank");
        }
        for(int m:orders[(b+8)%6]){
            auto start=now();double sum=0;
            for(int j=0;j<nb;j++){Result r=operation(m,q.pools.data()+j*N*5,N,q.submissions[j],t,tmp.data());sum+=r.width+r.risk+r.rank;}
            btime[m]=now()-start;digest+=sum;
        }
        if(b>=0){out.write(reinterpret_cast<char*>(single.data()),nb*3*sizeof(int64_t));out.write(reinterpret_cast<char*>(btime.data()),3*sizeof(Clock));}
    }
    std::cerr<<"families=";for(auto count:families)std::cerr<<count<<",";std::cerr<<"\nchecksum="<<digest<<"\n";
    return out.good()?0:1;
}
