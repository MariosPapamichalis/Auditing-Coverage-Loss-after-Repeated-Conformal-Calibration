#include <algorithm>
#include <array>
#include <cstdint>
#include <random>

// Each independent draw uniformly excludes 300 of 700 with a partial Fisher-Yates
// shuffle. The 40th largest of the remaining 400 is the 361st smallest.
extern "C" void sample(std::uint64_t seed, int draws, const int *descending,
                       int *quantile_row) {
    std::mt19937_64 rng(seed);
    std::array<int,700> permutation{};
    std::array<int,700> excluded{};
    for (int i=0; i<700; ++i) permutation[i]=i;
    for (int draw=1; draw<=draws; ++draw) {
        for (int i=0; i<300; ++i) {
            std::uniform_int_distribution<int> range(i,699);
            int pick = range(rng);
            std::swap(permutation[pick],permutation[i]);
            excluded[permutation[i]]=draw;
        }
        for (int j=0; j<5; ++j) {
            int count=0;
            for (int i=0; i<700; ++i) {
                int id=descending[700*j+i];
                if (excluded[id]!=draw && ++count==40) {
                    quantile_row[(draw-1)*5+j]=id;
                    break;
                }
            }
        }
    }
}
