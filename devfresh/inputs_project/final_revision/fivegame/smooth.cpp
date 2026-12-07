#include <cmath>
#include <algorithm>
#include <vector>
extern "C" double oracle(int n,int m,int nc,const int* key,const double* wx,const double* wy,const double*d,const double*v,double beta,double* gr) {
    std::vector<double> s(m);
    double out=0.;
    for(int i=0;i<n;i++){
        double top=-1e20;
        for(int j=0;j<m;j++){
            int u=i*m+j,k=key[u];
            double x=wx[u],y=wy[u];
            double f=(1-x)*((1-y)*v[k]+y*v[k+1])+x*((1-y)*v[k+nc]+y*v[k+nc+1]);
            s[j]=d[u]*(1-f);
            top=std::max(top,s[j]);
        }
        double sum=0.;
        for(double& z:s){ z=std::exp((z-top)/beta);sum+=z;}
        out+=(top+beta*std::log(sum))/n;
        for(int j=0;j<m;j++){
            int u=i*m+j,k=key[u]; double h=-d[u]*s[j]/sum/n,x=wx[u],y=wy[u];
            gr[k]+=h*(1-x)*(1-y);gr[k+1]+=h*(1-x)*y;
            gr[k+nc]+=h*x*(1-y);gr[k+nc+1]+=h*x*y;
        }
    }
    return out;
}
