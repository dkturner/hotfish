#define DEBUG_THREADS

#include <atomic>
#include <ranges>
#include <hotfish/threading.hpp>
#include "ut.hpp"

using namespace hotfish;

int main(int argc, char* argv[]) { 
    using namespace boost::ut;
#if false
    "basic_tasks"_test = [] {
        std::atomic<int> count(0);
        {
            auto pool = WorkerPool(4);
            for (int i = 0; i < 100; ++ i)
                pool.run([&]() { count++; std::cout << "." << std::flush; });
        }
        expect(count.load() == 100_i) << "not all tasks finished";
    };
#endif
    "parallel_tasks"_test = [] {
        auto pool = WorkerPool(4);
        std::vector<int> nPrimeFactors;
        nPrimeFactors.reserve(1000);
        auto n = std::views::iota(1, 1001);
        pool.transform(n.begin(), n.end(), std::back_inserter(nPrimeFactors), [](int n) {
            dlog("sieve executing!");
            std::vector<int> sieve;
            int primeDivisors = 0;
            try {
                for (int i = 2; i < n; ++i) {
                    bool composite = false;
                    for (int k : sieve) {
                        if (i % k == 0) {
                            composite = true;
                            break;
                        }
                    }
                    if (!composite) {
                        sieve.push_back(i);
                        if (n % i == 0) ++primeDivisors;
                    }
                }
            } catch (const std::exception& err) {
                dlog("whooops....");
            }
            dlog("sieve finished");
            return primeDivisors;
        });
        expect(nPrimeFactors.size() == 1000_i) << "not all tasks completed";
        int nprimes = std::count_if(nPrimeFactors.begin(), nPrimeFactors.end(), [](int k) { return k == 0; });
        --nprimes; // otherwise 1 would be counted as a prime because it has no prime divisors
        expect(nprimes == 168_i) << "didn't find 168 primes between 1 and 1000";
    };
}