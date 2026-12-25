#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include <omp.h>
using namespace std;

using Order = vector<int>;
using Metrics = array<double, 6>;
const double cuts[] = {0.1, 0.2, 0.3, 0.5};

Metrics curve(const Order& order, const vector<unsigned char>& cell, const Order& weight, double e) {
    double nt = 0, nc = 0, yt = 0, yc = 0, area = 0, q = 0;
    int k = 0, cut = 0;
    Metrics result{};
    for (int i : order) {
        for (int j = 0; j < weight[i]; j++) {
            int t = cell[i] / 2;
            nt += t;
            nc += 1 - t;
            yt += cell[i] == 3;
            yc += cell[i] == 1;
            q = nc ? yt - yc * nt / nc : yt;
            area += q;
            k++;
            if (k == int(order.size()/5))
                result[5] = (yt/e - yc/(1-e) - .001*k) / order.size();
            if (cut < 4 && k >= cuts[cut] * order.size()) {
                result[cut + 1] = nt && nc ? yt / nt - yc / nc : 0;
                cut++;
            }
        }
    }
    result[0] = area - q * (order.size() + 1) / 2;
    return result;
}

int main(int argc, char** argv) {
    if (argc != 6) return 1;
    double e = stod(argv[5]);
    int n = stoi(argv[1]), m = stoi(argv[2]), rounds = stoi(argv[3]);
    omp_set_num_threads(stoi(argv[4]));
    ifstream in("run/input.bin", ios::binary);
    vector<unsigned char> cell(n);
    in.read((char*)cell.data(), n);
    vector<Order> orders(m, Order(n));
    for (auto& order : orders) in.read((char*)order.data(), 4LL * n);
    if (!in) return 2;

    array<Order, 4> strata;
    for (int i = 0; i < n; i++) strata[cell[i]].push_back(i);
    Order ideal;
    for (int c : {3, 0, 2, 1})
        ideal.insert(ideal.end(), strata[c].begin(), strata[c].end());
    double best = curve(ideal, cell, Order(n, 1), e)[0];
    if (best <= 0) return 3;

    vector<Metrics> output((rounds + 1) * m);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b <= rounds; b++) {
        Order weight(n, b == 0 ? 1 : 0);
        if (b) {
            mt19937_64 rng(2718 + b);
            for (const auto& group : strata) {
                if (group.empty()) continue;
                uniform_int_distribution<int> pick(0, group.size() - 1);
                for (size_t i = 0; i < group.size(); i++)
                    weight[group[pick(rng)]]++;
            }
        }
        for (int j = 0; j < m; j++) {
            auto result = curve(orders[j], cell, weight, e);
            result[0] /= best;
            output[b * m + j] = result;
        }
    }
    ofstream out("run/metrics.bin", ios::binary);
    out.write((char*)output.data(), output.size() * sizeof(Metrics));
    return !out;
}
