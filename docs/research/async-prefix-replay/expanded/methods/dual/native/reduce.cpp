// Finite binary prefix decisions. Standard C++17, fixed integer threshold 20.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>

using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
enum Status { Wait, Yes, No };
constexpr int target = 3; // smallest h with 3^h >= 20

Status scan(const Bytes& rows, const Bytes& steps) {
    int lo = 0, hi = 0;
    bool possible = false;
    for (size_t i = 0; i < rows.size(); ++i) {
        lo += (rows[i] == 2) - steps[i];
        hi += (rows[i] != 1) - steps[i];
        if (lo >= target) return Yes;
        possible |= hi >= target;
    }
    return possible ? Wait : No;
}

struct Summary {
    int sum = 0, peak = 0;
};

Summary join(Summary a, Summary b) {
    return {a.sum + b.sum, std::max(a.peak, a.sum + b.peak)};
}

class Reducer {
protected:
    const Bytes& steps;
    Bytes rows;
    int n;
    Status status = Wait;
    bool valid = true;
    virtual void update(int i, bool won) = 0;

public:
    explicit Reducer(const Bytes& b) : steps(b), rows(b.size()), n(b.size()) {
        if (n < 8) status = No;
    }
    virtual ~Reducer() = default;
    Status observe(int i, bool won) {
        if (!valid) throw std::logic_error("invalid run");
        if (i < 0 || i >= n) throw std::out_of_range("slot");
        uint8_t code = won ? 2 : 1;
        if (rows[i] != 0 && rows[i] != code) {
            valid = false;
            throw std::logic_error("conflict");
        }
        if (!rows[i]) {
            rows[i] = code;
            if (status == Wait) update(i,won);
        }
        return status;
    }
    virtual size_t payload() const { return rows.size(); }
};

// Track the two extremal completions, with 32 slots per tree leaf.
class Indexed final : public Reducer {
    static constexpr int width = 32;
    int base = 1;
    std::vector<Summary> lo, hi;
    Summary block(int first, bool upper) const {
        Summary s;
        for (int j = first; j < std::min(first+width,n); ++j) {
            s.sum += (upper ? rows[j] != 1 : rows[j] == 2) - steps[j];
            s.peak = std::max(s.peak,s.sum);
        }
        return s;
    }
    void update(int i, bool won) override {
        auto& tree = won ? lo : hi;
        int pos = base + i / width;
        tree[pos] = block(i / width * width, !won);
        for (pos /= 2; pos; pos /= 2)
            tree[pos] = join(tree[2*pos],tree[2*pos + 1]);
        status = lo[1].peak >= target ? Yes : (hi[1].peak < target ? No : Wait);
    }

public:
    explicit Indexed(const Bytes& b) : Reducer(b) {
        while (base < (n + width - 1) / width) base *= 2;
        lo.resize(2*base);
        hi.resize(2*base);
        for (int i = 0; i < n; i += width) {
            lo[base + i/width] = block(i,false);
            hi[base + i/width] = block(i,true);
        }
        for (int p = base-1; p; --p) {
            lo[p] = join(lo[2*p],lo[2*p+1]);
            hi[p] = join(hi[2*p],hi[2*p+1]);
        }
    }
    size_t payload() const override { return rows.size() + (hi.size()+lo.size())*sizeof(Summary); }
};

// Consume each contiguous logical observation once and also check whether
// giving every later slot a win could still reach the horizon boundary.
struct Frontier {
    int next = 0, wins = 0, h = target;
    Status advance(const Bytes& rows, const Bytes& steps, int last) {
        const int n = rows.size();
        while (next < n && rows[next]) {
            h += steps[next];
            wins += rows[next++] == 2;
            if (wins >= h) return Yes;
        }
        return wins + n - next < last ? No : Wait;
    }
};

class Ordered final : public Reducer {
    Frontier frontier;
    int last;
    void update(int, bool) override {
        status = frontier.advance(rows,steps,last);
    }
public:
    explicit Ordered(const Bytes& b) : Reducer(b), last(std::accumulate(b.begin(),b.end(),target)) {}
};

template<bool WithFrontier>
class Binned final : public Reducer {
    Frontier frontier;
    std::vector<int> boundary;
    std::array<int,5> known{}, possible{}, ends{};
    int reports = 0;
    void update(int i, bool won) override {
        if constexpr (WithFrontier) {
            status = frontier.advance(rows,steps,boundary.back());
            if (status != Wait) return;
        }
        ++reports;
        int j = std::lower_bound(ends.begin(),ends.end(),i+1) - ends.begin();
        if (won) ++known[j]; else --possible[j];
        int w = 0, u = 0, start = 0;
        bool can_cross = false;
        for (size_t k = 0; k < ends.size(); ++k) {
            w += known[k];
            u += possible[k];
            if (w >= boundary[ends[k]]) { status = Yes; return; }
            can_cross |= u >= boundary[start+possible[k]];
            start = ends[k];
        }
        if (!can_cross) status = No;
        else if (reports == n) status = scan(rows,steps);
    }
public:
    explicit Binned(const Bytes& b) : Reducer(b), boundary(n+1,target) {
        for (int i = 0; i < n; ++i) boundary[i+1] = boundary[i]+b[i];
        ends = {n/16,n/8,n/4,n/2,n};
        int start = 0;
        for (size_t j = 0; j < ends.size(); ++j) {
            possible[j] = ends[j]-start;
            start = ends[j];
        }
    }
    size_t payload() const override { return rows.size()+sizeof(int)*boundary.size()+3*sizeof(ends); }
};

using Coarse = Binned<false>;
using Hybrid = Binned<true>;

void verify(const Bytes& source) {
    std::mt19937 rng(5291);
    int matches = 0;
    for (int n : {5,8,17,31,32,33,64,129,513}) {
        Bytes steps(source.begin(),source.begin()+n);
        for (int run = 0; run < 80; ++run) {
            Indexed indexed(steps); Ordered ordered(steps); Coarse coarse(steps); Hybrid hybrid(steps);
            Bytes state(n);
            std::vector<int> order(n);
            std::iota(order.begin(),order.end(),0);
            std::shuffle(order.begin(),order.end(),rng);
            for (int slot : order) {
                bool won = rng() % 100 < unsigned(25 + 25*(run%3));
                state[slot] = 1 + won;
                Status exact = scan(state,steps);
                if (indexed.observe(slot,won) != exact) throw std::logic_error("differential mismatch");
                Status fifo = ordered.observe(slot,won), bins = coarse.observe(slot,won);
                if (hybrid.observe(slot,won) != (fifo == Wait ? bins : fifo))
                    throw std::logic_error("hybrid disagrees with combined oracle");
                for (auto other : {fifo,bins})
                    if (other != Wait && exact != other) throw std::logic_error("unsound control");
                ++matches;
            }
            int last = order.back();
            for (Reducer* gate : std::array<Reducer*,4>{&indexed,&ordered,&coarse,&hybrid})
                if (gate->observe(last,state[last]==2) != scan(state,steps))
                    throw std::logic_error("final or duplicate mismatch");
        }
    }
    std::cout << "{\"differential_reports\":" << matches << "}\n";
}

template<class T> void bench(const Bytes& b, const std::string& name) {
    const int n = b.size();
    int stride = uint64_t(2654435761u) % n;
    while (std::gcd(stride,n) != 1) ++stride;
    int slot = n/3;
    auto start = Clock::now();
    T reducer(b);
    auto ready = Clock::now();
    auto cpu = std::clock();
    int first = 0;
    std::array<int,3> states{};
    for (int j = 1; j <= n; ++j) {
        auto s = reducer.observe(slot,slot & 1);
        ++states[s];
        if (s != Wait && !first) first = j;
        slot += stride;
        if (slot >= n) slot -= n;
    }
    double seconds = std::chrono::duration<double>(Clock::now()-ready).count();
    double cpu_seconds = double(std::clock()-cpu) / CLOCKS_PER_SEC;
    double setup = std::chrono::duration<double>(ready-start).count();
    struct rusage usage {};
    getrusage(RUSAGE_SELF,&usage);
    if (states[Yes] || !states[No]) throw std::logic_error("wrong final decision");
    std::cout << "{\"method\":\"" << name << "\",\"slots\":" << n
              << ",\"reports\":" << n << ",\"first_no_report\":" << first
              << ",\"wait\":" << states[Wait] << ",\"yes\":" << states[Yes] << ",\"no\":" << states[No]
              << ",\"init_wall_s\":" << setup << ",\"report_wall_s\":" << seconds
              << ",\"report_cpu_s\":" << cpu_seconds << ",\"reports_per_wall_s\":" << n/seconds
              << ",\"barrier_bytes\":" << b.size() << ",\"reducer_buffer_bytes\":" << reducer.payload()
              << ",\"peak_rss_kib\":" << usage.ru_maxrss << "}\n";
}

int main(int argc,char** argv) {
    if (argc != 3) return 2;
    std::ifstream file(argv[1],std::ios::binary);
    if (!file) return 2;
    Bytes b((std::istreambuf_iterator<char>(file)),{});
    if (b.size()<513 || b.size()>100000000 || *std::max_element(b.begin(),b.end()) > 1) return 2;
    std::string task(argv[2]);
    if (task == "verify") verify(b);
    else if (task == "indexed") bench<Indexed>(b,task);
    else if (task == "ordered") bench<Ordered>(b,task);
    else if (task == "coarse") bench<Coarse>(b,task);
    else if (task == "hybrid") bench<Hybrid>(b,task);
    else return 2;
}
