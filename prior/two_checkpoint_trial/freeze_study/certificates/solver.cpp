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

// A 20-draw list comprises a uniformly chosen first item and 19 other
// items sampled without replacement from B larger i.i.d. draws on one pool.
extern "C" void integrate_witness(
    int pools, int m, int ng, int threads, const int *grade,
    const double *noise, const double *flags, const double *proxy,
    const double *truth, const double *width, const double *mass,
    const double *center, double *loss_out, double *count_out
) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int p = 0; p < pools; ++p) {
        int off = p*m;
        std::vector<int> indx(m);
        std::vector<double> priority(m);
        std::vector<int> first_by_grade(ng, -1), link(m, -1);
        for (int f = 0; f < m; ++f) {
            const int g = grade[off+f];
            link[f] = first_by_grade[g];
            first_by_grade[g] = f;
        }
        for (int g = 0; g < ng; ++g) {
            if (first_by_grade[g] < 0) continue;
            std::iota(indx.begin(), indx.end(), 0);
            for (int i = 0; i < m; ++i) {
                const int j = off+i;
                priority[i] = (1-flags[j])*(center[g]-proxy[j])+noise[j];
            }
            std::stable_sort(indx.begin(), indx.end(), [&](int x, int y) {
                return priority[x]>priority[y];
            });
            for (int f = first_by_grade[g]; f >= 0; f = link[f]) {
                int j = 0;
                double remainder = 1./m;
                for (int i : indx) {
                    if (i == f || mass[j] == 0.) break;
                    if (width[off+i] > width[off+f]) continue;
                    double d = truth[off+f]-truth[off+i];
                    const double prob = mass[j]/m;
                    loss_out[off+i] += d*prob;
                    count_out[off+i] += prob;
                    remainder -= prob;
                    ++j;
                }
                count_out[off+f] += std::max(0., remainder);
            }
        }
    }
}
