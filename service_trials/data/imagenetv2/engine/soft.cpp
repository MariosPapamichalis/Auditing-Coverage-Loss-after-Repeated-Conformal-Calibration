#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

extern "C" double soft_loss(
    int n, int m, int nr, const int *cell, const double *wx,
    const double *wy, const double *loss, const unsigned char *eligible,
    const double *flag, double temperature, double *gradient
) {
    std::vector<double> payoff(m);
    double result = 0.;
    for (int i = 0; i < n; ++i) {
        double top = -1e20;
        for (int j = 0; j < m; ++j) {
            const int u = i*m+j;
            if (!eligible[u]) {
                payoff[j] = -1e20;
                continue;
            }
            const int k = cell[u];
            const double x = wx[u], y = wy[u];
            const double phi = (1-x)*((1-y)*flag[k]+y*flag[k+1])
                +x*((1-y)*flag[k+nr]+y*flag[k+nr+1]);
            payoff[j] = (1-phi)*loss[u];
            top = std::max(top, payoff[j]);
        }
        double total = 0.;
        for (double& v : payoff) {
            v = std::exp((v-top)/temperature);
            total += v;
        }
        result += (top+temperature*std::log(total))/n;
        for (int j = 0; j < m; ++j) {
            const int u = i*m+j;
            if (!eligible[u]) continue;
            const int k = cell[u];
            const double v = -loss[u]*payoff[j]/total/n, x=wx[u], y=wy[u];
            gradient[k]      += v*(1-x)*(1-y);
            gradient[k+1]    += v*(1-x)*y;
            gradient[k+nr]   += v*x*(1-y);
            gradient[k+nr+1] += v*x*y;
        }
    }
    return result;
}

