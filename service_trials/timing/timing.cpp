// Native serial audit driver and separate rank custodian on a connected Unix-domain socket.
#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

constexpr int block_size=1000, blocks=12, releases=block_size*blocks;
using clock_type=std::chrono::steady_clock;
using u32=uint32_t;
struct Request { u32 pool, artifact; };
static_assert(sizeof(Request)==8);
enum Method { Fresh, Eager, Deferred };

template<class T> std::vector<T> load(const std::string& name, size_t n) {
    std::ifstream f(name, std::ios::binary | std::ios::ate);
    if (!f || f.tellg()!=static_cast<std::streamoff>(n*sizeof(T))) throw std::runtime_error(name);
    std::vector<T> data(n);
    f.seekg(0); f.read(reinterpret_cast<char*>(data.data()), n*sizeof(T));
    if (!f) throw std::runtime_error(name);
    return data;
}
void pin(int cpu) {
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu,&set);
    if (sched_setaffinity(0,sizeof(set),&set)!=0) throw std::runtime_error("pin");
}
void send_packet(int fd,const void* data, size_t size) {
    if (send(fd,data,size,0)!=static_cast<ssize_t>(size)) throw std::runtime_error("send");
}
bool receive(int fd, void* data, size_t size) {
    ssize_t n=recv(fd,data,size,0);
    if (n==0) return false;
    if (n!=static_cast<ssize_t>(size)) throw std::runtime_error("receive");
    return true;
}
void custodian(int fd, const std::string& folder) {
    const auto pools=load<uint16_t>(folder+"/pools.bin",releases*160*5);
    const u32 ready=1; send_packet(fd,&ready,sizeof(ready));
    Request req;
    while (receive(fd,&req,sizeof(req))) {
        if (req.pool>=releases || req.artifact>=1280) throw std::runtime_error("invalid request");
        const auto* s=pools.data()+req.pool*160*5+req.artifact/256;
        u32 rank=0;
        for (int i=0;i<160;++i) rank+=s[5*i]<=req.artifact;
        send_packet(fd,&rank,sizeof(rank));
    }
}
struct Lookup {
    std::vector<double> coins, low, high, flag, fresh;
};
struct Workload {
    std::vector<u32> ids, ranks;
    std::vector<uint8_t> expected, expected_fresh;
};
struct Run {
    double ns_per_release;
    int queries=0;
};
Run run(int fd,int begin,Method m,const Workload& w,const Lookup& l) {
    std::array<uint8_t,block_size> decisions;
    std::array<u32,block_size> queried_ranks{};
    int calls=0;
    const auto start=clock_type::now();
    for (int i=0;i<block_size;++i) {
        const u32 pool=begin+i, id=w.ids[pool];
        const double coin=l.coins[pool];
        if (m==Fresh) decisions[i]=coin<=l.fresh[id];
        else if (m==Deferred && coin<=l.low[id]) decisions[i]=true;
        else if (m==Deferred && coin>l.high[id]) decisions[i]=false;
        else {
            const Request req={pool,id}; u32 rank;
            send_packet(fd,&req,sizeof(req));
            if (!receive(fd,&rank,sizeof(rank)) || rank<91 || rank>160) throw std::runtime_error("rank");
            queried_ranks[i]=rank;
            ++calls;
            decisions[i]=coin<=l.flag[id*70+rank-91];
        }
    }
    const auto stop=clock_type::now();
    for (int i=0;i<block_size;++i) {
        if (decisions[i]!=(m==Fresh?w.expected_fresh:w.expected)[begin+i]) throw std::runtime_error("decision mismatch");
        if (queried_ranks[i] && queried_ranks[i]!=w.ranks[begin+i]) throw std::runtime_error("rank mismatch");
    }
    return {std::chrono::duration<double,std::nano>(stop-start).count()/block_size,calls};
}
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    const std::string folder=argv[1];
    cpu_set_t allowed; if(sched_getaffinity(0,sizeof(allowed),&allowed)) return 2;
    std::vector<int> cpus;
    for(int cpu=0;cpu<CPU_SETSIZE;++cpu) if(CPU_ISSET(cpu,&allowed)) cpus.push_back(cpu);
    if(cpus.size()<2) return 2;
    int fd[2];
    if(socketpair(AF_UNIX,SOCK_SEQPACKET,0,fd)) return 2;
    pid_t pid=fork(); if(pid<0) return 2;
    if(pid==0) {
        close(fd[0]); pin(cpus.back()); custodian(fd[1],folder); close(fd[1]); _exit(0);
    }
    close(fd[1]); pin(cpus[cpus.size()-2]);
    u32 ready; if(!receive(fd[0],&ready,sizeof(ready)) || ready!=1) return 2;
    std::cerr<<"Client CPU "<<cpus[cpus.size()-2]<<", custodian CPU "<<cpus.back()<<"\n";
    const Lookup l={load<double>(folder+"/coins.bin",releases),load<double>(folder+"/low.bin",1280),
                    load<double>(folder+"/high.bin",1280),load<double>(folder+"/rank.bin",1280*70),
                    load<double>(folder+"/fresh.bin",1280)};
    std::cout<<"search,block,repeat,order,method,ns_per_release,queries\n";
    for (int pi : {0,10}) {
        const std::string tag=std::to_string(pi)+".bin";
        Workload w={load<u32>(folder+"/ids"+tag,releases),load<u32>(folder+"/ranks"+tag,releases),
                    load<uint8_t>(folder+"/expected"+tag,releases),load<uint8_t>(folder+"/expected_fresh"+tag,releases)};
        for (Method m : {Fresh,Eager,Deferred}) run(fd[0],0,m,w,l);
        std::array<Method,3> perm={Fresh,Eager,Deferred};
        for(int b=0;b<blocks;++b) {
            for(int j=0;j<3;++j) {
                for(int k=0;k<3;++k) {
                    Method m=perm[(k+j)%3];
                    Run x=run(fd[0],b*block_size,m,w,l);
                    std::cout<<pi<<","<<b<<","<<j<<","<<k<<","<<m<<","<<x.ns_per_release<<","<<x.queries<<"\n";
                }
            }
            std::next_permutation(perm.begin(),perm.end());
        }
    }
    close(fd[0]);int status=0;
    return waitpid(pid,&status,0)==pid && WIFEXITED(status)&&WEXITSTATUS(status)==0 ? 0 : 2;
}
