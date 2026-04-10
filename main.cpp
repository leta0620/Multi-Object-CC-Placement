// =============================================================================
// main.cpp
// 多目標最佳化器：在滿足 Centroid Coincidence (CC) 對稱約束下，
// 對類比電路中的裝置單元進行 2D 陣列配置，
// 同時最小化 invDispersion、LDE、routing 三個目標，
// 並以硬約束限制 diffusion break 與 dummy 數量。
// 使用多目標模擬退火（Multi-Objective Simulated Annealing）框架，
// 維護一個 Pareto archive（非支配解集合）。
// =============================================================================

// ============ 互動式除錯開關 ============
// 定義此巨集以啟用逐步擾動觀察模式（單執行緒，每輪等待使用者按 n）
// define INTERACTIVE_DEBUG
// ========================================

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

// =============================================================================
// namespace util
// 全域輔助函式與常數：浮點比較、曼哈頓距離、隨機數產生器、
// 隨機選取、機率判斷、數值裁切。
// =============================================================================
namespace util {
    // 用作「極大值」的常數（代替 infinity）
    static constexpr double kInf = 1e100;

    // 浮點近似相等：|a - b| <= eps 視為相等
    inline bool almostEqual(double a, double b, double eps = 1e-9) {
        return std::fabs(a - b) <= eps;
    }

    // 曼哈頓距離（L1）：|row差| + |col差|
    inline int manhattan(const std::pair<int, int>& a, const std::pair<int, int>& b) {
        return std::abs(a.first - b.first) + std::abs(a.second - b.second);
    }

    // 全域隨機數產生器（固定種子 42，確保可重現）
    inline std::mt19937& rng() {
        static std::mt19937 gen(42);
        return gen;
    }

    // 從 vector 中均勻隨機選取一個元素
    template <typename T>
    const T& randomChoice(const std::vector<T>& v) {
        std::uniform_int_distribution<int> dist(0, static_cast<int>(v.size()) - 1);
        return v[dist(rng())];
    }

    // 以機率 p 回傳 true（用於模擬退火的接受判斷）
    inline bool probability(double p) {
        p = std::max(0.0, std::min(1.0, p));
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        return dist(rng()) <= p;
    }

    // 數值裁切到 [lo, hi]
    template <typename T>
    inline T clamp(const T& v, const T& lo, const T& hi) {
        return (v < lo) ? lo : (v > hi ? hi : v);
    }
}  // namespace util

// =============================================================================
// struct Device
// 代表一個裝置（如 MOSFET）。
//   name   : 裝置名稱（"A", "B" 等）
//   units  : 要放多少個單元到陣列中
//   net_s  : source 端所連的 net 索引
//   net_d  : drain  端所連的 net 索引
//   net_g  : gate   端所連的 net 索引
// =============================================================================
struct Device {
    std::string name;
    int units = 0;
    int net_s = -1;
    int net_d = -1;
    int net_g = -1;
};

// =============================================================================
// struct Net
// 代表一個電氣網路（目前只有名稱）。
// =============================================================================
struct Net {
    std::string name;
};

// =============================================================================
// struct Problem
// 定義配置問題：陣列大小、裝置清單、網路清單。
// =============================================================================
struct Problem {
    int rows = 0;  // 陣列列數
    int cols = 0;  // 陣列行數
    std::vector<Device> devices;
    std::vector<Net> nets;

    // 所有裝置的單元數總和
    int totalUnits() const {
        int s = 0;
        for (const auto& d : devices) s += d.units;
        return s;
    }

    // =========================================================================
    // computeGridSize
    // 根據長寬比 K（cols/rows）自動計算 rows 和 cols。
    //   K = cols / rows，例如 K=2 表示 cols 是 rows 的兩倍。
    //   K 可以是小數，例如 K=1.5。
    //   rows 必須是偶數（CC 鏡像需要上下對稱）。
    //   rows * cols >= totalUnits()，不足的部分由 dummy 填補。
    // =========================================================================
    void computeGridSize(double K) {
        const int total = totalUnits();
        if (total <= 0 || K <= 0.0) {
            rows = 0;
            cols = 0;
            return;
        }

        // rows ≈ sqrt(total / K), 取最小的偶數使得 rows * cols >= total
        int bestRows = 2;
        int bestCols = static_cast<int>(std::ceil(static_cast<double>(total) / 2.0));

        for (int r = 2; ; r += 2) {
            int c = static_cast<int>(std::ceil(K * r));
            if (c < 1) c = 1;
            if (r * c >= total) {
                bestRows = r;
                bestCols = c;
                break;
            }
        }

        rows = bestRows;
        cols = bestCols;
    }
};

// =============================================================================
// struct Objectives
// 一個配置方案的所有目標值（全部要最小化）。
//   invDispersion  : 1/dispersion（dispersion越大越好，倒數後越小越好）
//   lde            : LDE 失配指標
//   routing        : 佈線成本估計
//   diffusionBreak : 水平相鄰不同裝置邊界數（硬約束）
//   dummyCount     : 空白 cell 數量（硬約束）
// =============================================================================
struct Objectives {
    double invDispersion = util::kInf;
    double lde = util::kInf;
    double routing = util::kInf;
    int diffusionBreak = std::numeric_limits<int>::max();
    int dummyCount = std::numeric_limits<int>::max();
};

// =============================================================================
// struct ArchiveRange
// 記錄三個連續目標的 min/max，用於標準化 domination amount。
// =============================================================================
struct ArchiveRange {
    double invDispersionMin = util::kInf, invDispersionMax = -util::kInf;
    double ldeMin = util::kInf, ldeMax = -util::kInf;
    double routingMin = util::kInf, routingMax = -util::kInf;

    // 用一個 Objectives 更新 min/max 範圍
    void update(const Objectives& o) {
        invDispersionMin = std::min(invDispersionMin, o.invDispersion);
        invDispersionMax = std::max(invDispersionMax, o.invDispersion);
        ldeMin = std::min(ldeMin, o.lde);
        ldeMax = std::max(ldeMax, o.lde);
        routingMin = std::min(routingMin, o.routing);
        routingMax = std::max(routingMax, o.routing);
    }

    // 回傳 (hi - lo)，下限 1e-9 避免零除
    double range(double lo, double hi) const {
        return std::max(1e-9, hi - lo);
    }
};

// =============================================================================
// struct Placement
// 一個配置方案：grid[r][c] = 裝置索引，-1 代表 dummy/空。
// =============================================================================
struct Placement {
    std::vector<std::vector<int>> grid;
    Objectives obj;

    // 兩個 placement 相等 iff grid 完全一樣
    bool operator==(const Placement& other) const {
        return grid == other.grid;
    }
};

// =============================================================================
// struct PlacementHash
// 為 Placement 提供雜湊（供 unordered_set/map 使用）。
// =============================================================================
struct PlacementHash {
    std::size_t operator()(const Placement& p) const {
        std::size_t h = 0;
        for (const auto& row : p.grid) {
            for (int x : row) {
                h ^= std::hash<int>{}(x + 1315423911 + (h << 6) + (h >> 2));
            }
        }
        return h;
    }
};

// =============================================================================
// class Evaluator
// 計算一個 Placement 的所有目標值。
// =============================================================================
class Evaluator {
public:
    explicit Evaluator(const Problem& problem) : prob_(problem) {}

    // 主要介面：計算並回傳所有 Objectives
    Objectives evaluate(const Placement& p) const {
        Objectives o;

        // (1) dispersion 取倒數 → 越小越好
        const double disp = degreeOfDispersion(p);
        o.invDispersion = (disp <= 1e-9) ? util::kInf : (1.0 / disp);

        // (2) LDE 失配指標
        o.lde = ldeMetric(p);

        // (3) 佈線成本
        o.routing = routingCost(p);

        // (4)(5) 硬約束用的計數
        o.diffusionBreak = diffusionBreakCount(p);
        o.dummyCount = dummyCount(p);
        return o;
    }

    // =========================================================================
    // degreeOfDispersion
    // 量化裝置在陣列中的「交錯程度」。
    // 掃描所有相鄰 cell 對（右方＋下方），計算「兩邊都不是 dummy 且裝置
    // 不同」的對數，再用公式標準化到 [-1, 1]。越接近 1 = 交錯越好。
    // =========================================================================
    double degreeOfDispersion(const Placement& p) const {
        const int nr = prob_.rows;
        const int nc = prob_.cols;
        if (nr <= 0 || nc <= 0) return 0.0;

        int sumOK = 0;     // 兩邊都非 dummy 且裝置不同的相鄰對數
        int totalPairs = 0; // 兩邊都非 dummy 的相鄰對數（有效對總數）
        for (int r = 0; r < nr; ++r) {
            for (int c = 0; c < nc; ++c) {
                if (p.grid[r][c] < 0) continue;
                if (c + 1 < nc && p.grid[r][c + 1] >= 0) {
                    ++totalPairs;
                    sumOK += (p.grid[r][c] != p.grid[r][c + 1]) ? 1 : 0;
                }
                if (r + 1 < nr && p.grid[r + 1][c] >= 0) {
                    ++totalPairs;
                    sumOK += (p.grid[r][c] != p.grid[r + 1][c]) ? 1 : 0;
                }
            }
        }

        if (totalPairs <= 0) return 0.0;
        return static_cast<double>(sumOK) / static_cast<double>(totalPairs);
    }

    // =========================================================================
    // ldeMetric
    // Layout Dependent Effect 簡化指標。
    // 對每個裝置累加「離四邊邊界距離的倒數和」，取平均後，
    // 計算所有裝置對的平均差異絕對值總和。差異越小 = 越匹配。
    // =========================================================================
    double ldeMetric(const Placement& p) const {
        std::vector<double> invWPE(prob_.devices.size(), 0.0);
        std::vector<int> counts(prob_.devices.size(), 0);

        for (int r = 0; r < prob_.rows; ++r) {
            for (int c = 0; c < prob_.cols; ++c) {
                int d = p.grid[r][c];
                if (d < 0) continue;
                const double xu = static_cast<double>(c + 1);
                const double yu = static_cast<double>(r + 1);
                const double cols = static_cast<double>(prob_.cols);
                const double rows = static_cast<double>(prob_.rows);

                invWPE[d] += 1.0 / xu + 1.0 / (cols + 1.0 - xu) +
                    1.0 / yu + 1.0 / (rows + 1.0 - yu);
                counts[d]++;
            }
        }

        double totalMismatch = 0.0;
        for (int i = 0; i < static_cast<int>(prob_.devices.size()); ++i) {
            for (int j = i + 1; j < static_cast<int>(prob_.devices.size()); ++j) {
                const double ai = counts[i] ? invWPE[i] / counts[i] : 0.0;
                const double aj = counts[j] ? invWPE[j] / counts[j] : 0.0;
                totalMismatch += std::fabs(ai - aj);
            }
        }
        return totalMismatch;
    }

    // =========================================================================
    // routingCost
    // 對每個 net 收集所有 pin 座標，用 RMST + Steiner heuristic 估計佈線成本。
    // pin 很大時退回 RMST，避免時間爆炸。
    // =========================================================================
    double routingCost(const Placement& p) const {
        std::unordered_map<int, std::vector<std::pair<int, int>>> netToPins;

        for (int r = 0; r < prob_.rows; ++r) {
            for (int c = 0; c < prob_.cols; ++c) {
                int d = p.grid[r][c];
                if (d < 0) continue;
                const auto& dev = prob_.devices[d];
                std::pair<int, int> loc = { r, c };
                netToPins[dev.net_g].push_back(loc);
                netToPins[dev.net_s].push_back(loc);
                netToPins[dev.net_d].push_back(loc);
            }
        }

        double total = 0.0;
        for (const auto& kv : netToPins) {
            auto pts = uniquePoints(kv.second);
            if (pts.size() <= 1) continue;

            if (pts.size() > kSteinerPinThreshold) {
                total += rmstCost(pts);
            }
            else {
                total += steinerHeuristicCost(pts);
            }
        }
        return total;
    }

    // =========================================================================
    // diffusionBreakCount
    // Dummy cell 會切斷 diffusion chain；經過 dummy 後，下一個連續段的
    // 電晶體可以重新選擇從 S 或 D 開始。
    // 對每一列，先切出所有「連續非 dummy」的段（segment），每個段獨立
    // 嘗試兩種起始方向（S起 / D起），取 break 較少的，再加總。
    // 段內的 S/D 交替以段內相對位置（0, 1, 2, …）計算。
    // =========================================================================
    int diffusionBreakCount(const Placement& p) const {
        int total = 0;
        for (int r = 0; r < prob_.rows; ++r) {
            int c = 0;
            while (c < prob_.cols) {
                // 跳過 dummy
                if (p.grid[r][c] < 0) { ++c; continue; }
                // 找連續非 dummy 段的結尾
                int segStart = c;
                while (c < prob_.cols && p.grid[r][c] >= 0) ++c;
                // segment = [segStart, c)，段內相對位置 pos = 0, 1, 2, ...
                int cntS = 0, cntD = 0;
                for (int k = segStart; k + 1 < c; ++k) {
                    const int posInSeg = k - segStart;
                    const int leftDev  = p.grid[r][k];
                    const int rightDev = p.grid[r][k + 1];
                    if (segRightNet(leftDev, posInSeg, true) != segLeftNet(rightDev, posInSeg + 1, true))
                        ++cntS;
                    if (segRightNet(leftDev, posInSeg, false) != segLeftNet(rightDev, posInSeg + 1, false))
                        ++cntD;
                }
                total += std::min(cntS, cntD);
            }
        }
        return total;
    }

    // =========================================================================
    // dummyCount
    // 計算 dummy/空 cell 的數量。
    // =========================================================================
    int dummyCount(const Placement& p) const {
        int cnt = 0;
        for (int r = 0; r < prob_.rows; ++r) {
            for (int c = 0; c < prob_.cols; ++c) {
                if (p.grid[r][c] < 0) cnt++;
            }
        }
        return cnt;
    }

private:
    static constexpr int kSteinerPinThreshold = 32;

    struct Edge {
        int u = -1;
        int v = -1;
        int w = 0;
    };

    struct DSU {
        std::vector<int> p;
        std::vector<int> r;

        explicit DSU(int n = 0) : p(n), r(n, 0) {
            std::iota(p.begin(), p.end(), 0);
        }

        int find(int x) {
            if (p[x] == x) return x;
            return p[x] = find(p[x]);
        }

        bool unite(int a, int b) {
            a = find(a);
            b = find(b);
            if (a == b) return false;
            if (r[a] < r[b]) std::swap(a, b);
            p[b] = a;
            if (r[a] == r[b]) ++r[a];
            return true;
        }
    };

    static std::vector<std::pair<int, int>> uniquePoints(std::vector<std::pair<int, int>> pts) {
        std::sort(pts.begin(), pts.end());
        pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
        return pts;
    }

    // startWithS=true : col0 左端=S, 右端=D (原始假設)
    // startWithS=false: col0 左端=D, 右端=S (翻轉假設)
    int segLeftNet(int devIdx, int pos, bool startWithS) const {
        const auto& d = prob_.devices[devIdx];
        bool isS = (pos % 2 == 0) ? startWithS : !startWithS;
        return isS ? d.net_s : d.net_d;
    }

    int segRightNet(int devIdx, int pos, bool startWithS) const {
        const auto& d = prob_.devices[devIdx];
        bool isS = (pos % 2 == 0) ? startWithS : !startWithS;
        return isS ? d.net_d : d.net_s;
    }

    int leftTerminalNet(int devIdx, int col, bool startWithS) const {
        const auto& d = prob_.devices[devIdx];
        bool isS = (col % 2 == 0) ? startWithS : !startWithS;
        return isS ? d.net_s : d.net_d;
    }

    int rightTerminalNet(int devIdx, int col, bool startWithS) const {
        const auto& d = prob_.devices[devIdx];
        bool isS = (col % 2 == 0) ? startWithS : !startWithS;
        return isS ? d.net_d : d.net_s;
    }

    bool canShareDiffusionAtBoundary(int leftDev, int leftCol, int rightDev, int rightCol) const {
        if (leftDev < 0 || rightDev < 0) return false;
        // 只要有一種起始方式能 share 就算可以
        for (int s = 0; s < 2; ++s) {
            bool sw = (s == 0);
            if (rightTerminalNet(leftDev, leftCol, sw) == leftTerminalNet(rightDev, rightCol, sw))
                return true;
        }
        return false;
    }

    static double totalWeight(const std::vector<Edge>& e) {
        double s = 0.0;
        for (const auto& x : e) s += x.w;
        return s;
    }

    static void addUndirectedEdge(std::vector<Edge>& edges,
        int a,
        int b,
        const std::vector<std::pair<int, int>>& nodes) {
        if (a == b) return;
        if (a > b) std::swap(a, b);
        const int w = util::manhattan(nodes[a], nodes[b]);
        for (auto& e : edges) {
            int x = e.u;
            int y = e.v;
            if (x > y) std::swap(x, y);
            if (x == a && y == b) {
                if (w < e.w) e.w = w;
                return;
            }
        }
        edges.push_back({ a, b, w });
    }

    static bool isConnectedTree(int nodeCount, const std::vector<Edge>& edges) {
        if (nodeCount == 0) return false;
        if (static_cast<int>(edges.size()) != nodeCount - 1) return false;
        DSU dsu(nodeCount);
        for (const auto& e : edges) {
            if (!dsu.unite(e.u, e.v)) return false;
        }
        const int root = dsu.find(0);
        for (int i = 1; i < nodeCount; ++i) {
            if (dsu.find(i) != root) return false;
        }
        return true;
    }

    static std::vector<Edge> sparseMST(int nodeCount, std::vector<Edge> edges) {
        std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) {
            if (a.w != b.w) return a.w < b.w;
            if (a.u != b.u) return a.u < b.u;
            return a.v < b.v;
            });

        DSU dsu(nodeCount);
        std::vector<Edge> mst;
        mst.reserve(std::max(0, nodeCount - 1));
        for (const auto& e : edges) {
            if (dsu.unite(e.u, e.v)) {
                mst.push_back(e);
                if (static_cast<int>(mst.size()) == nodeCount - 1) break;
            }
        }

        if (!isConnectedTree(nodeCount, mst)) return {};
        return mst;
    }

    double rmstCost(const std::vector<std::pair<int, int>>& pts) const {
        const int n = static_cast<int>(pts.size());
        if (n <= 1) return 0.0;

        std::vector<int> key(n, std::numeric_limits<int>::max());
        std::vector<bool> inMST(n, false);
        key[0] = 0;

        double total = 0.0;
        for (int it = 0; it < n; ++it) {
            int u = -1;
            for (int i = 0; i < n; ++i) {
                if (!inMST[i] && (u == -1 || key[i] < key[u])) u = i;
            }
            inMST[u] = true;
            total += key[u];
            for (int v = 0; v < n; ++v) {
                if (u == v || inMST[v]) continue;
                const int w = util::manhattan(pts[u], pts[v]);
                if (w < key[v]) key[v] = w;
            }
        }
        return total;
    }

    // =========================================================================
    // steinerHeuristicCost
    // 啟發式估計 Rectilinear Steiner Tree 代價。
    // 先建 RMST，再反覆嘗試加入 Steiner node；每次 trial 後用 sparse MST
    // 確保結果仍是合法連通樹，避免刪錯邊。
    // =========================================================================
    double steinerHeuristicCost(const std::vector<std::pair<int, int>>& pins) const {
        const std::vector<std::pair<int, int>> pts = uniquePoints(pins);
        if (pts.size() <= 1) return 0.0;

        const int n = static_cast<int>(pts.size());
        std::vector<int> key(n, std::numeric_limits<int>::max());
        std::vector<int> parent(n, -1);
        std::vector<bool> inMST(n, false);
        key[0] = 0;

        for (int it = 0; it < n; ++it) {
            int u = -1;
            for (int i = 0; i < n; ++i) {
                if (!inMST[i] && (u == -1 || key[i] < key[u])) u = i;
            }
            inMST[u] = true;
            for (int v = 0; v < n; ++v) {
                if (u == v || inMST[v]) continue;
                const int w = util::manhattan(pts[u], pts[v]);
                if (w < key[v]) {
                    key[v] = w;
                    parent[v] = u;
                }
            }
        }

        std::vector<std::pair<int, int>> nodes = pts;
        std::vector<Edge> edges;
        edges.reserve(std::max(0, n - 1));
        for (int i = 1; i < n; ++i) {
            edges.push_back({ i, parent[i], util::manhattan(nodes[i], nodes[parent[i]]) });
        }

        bool improved = true;
        while (improved) {
            improved = false;
            double bestGain = 0.0;
            TrialResult bestTrial;

            for (int ni = 0; ni < static_cast<int>(nodes.size()); ++ni) {
                for (int ei = 0; ei < static_cast<int>(edges.size()); ++ei) {
                    TrialResult trial = trialAddSteiner(nodes, edges, ni, ei);
                    if (trial.gain > bestGain + 1e-9) {
                        bestGain = trial.gain;
                        bestTrial = std::move(trial);
                        improved = true;
                    }
                }
            }

            if (improved) {
                nodes = std::move(bestTrial.nodes);
                edges = std::move(bestTrial.edges);
            }
        }

        return totalWeight(edges);
    }

    struct TrialResult {
        double gain = 0.0;
        std::vector<std::pair<int, int>> nodes;
        std::vector<Edge> edges;
    };

    // =========================================================================
    // trialAddSteiner
    // 把 nodes[nodeIdx] 投影到 edges[edgeIdx] 的矩形上形成 Steiner node。
    // 與原本「全域刪最長邊」不同，這裡會把候選圖重新做一次 sparse MST，
    // 確保新解仍然是合法連通樹。
    // =========================================================================
    TrialResult trialAddSteiner(const std::vector<std::pair<int, int>>& nodes,
        const std::vector<Edge>& edges,
        int nodeIdx,
        int edgeIdx) const {
        TrialResult out;
        out.nodes = nodes;
        out.edges = edges;

        const std::pair<int, int> n = nodes[nodeIdx];
        const Edge e = edges[edgeIdx];
        const std::pair<int, int> u = nodes[e.u];
        const std::pair<int, int> v = nodes[e.v];

        const int px = util::clamp(n.first, std::min(u.first, v.first), std::max(u.first, v.first));
        const int py = util::clamp(n.second, std::min(u.second, v.second), std::max(u.second, v.second));
        const std::pair<int, int> p = { px, py };

        int pIdx = -1;
        for (int i = 0; i < static_cast<int>(out.nodes.size()); ++i) {
            if (out.nodes[i] == p) {
                pIdx = i;
                break;
            }
        }
        if (pIdx == -1) {
            pIdx = static_cast<int>(out.nodes.size());
            out.nodes.push_back(p);
        }

        std::vector<Edge> candidate;
        candidate.reserve(edges.size() + 3);
        for (int i = 0; i < static_cast<int>(edges.size()); ++i) {
            if (i == edgeIdx) continue;
            candidate.push_back(edges[i]);
        }

        addUndirectedEdge(candidate, pIdx, e.u, out.nodes);
        addUndirectedEdge(candidate, pIdx, e.v, out.nodes);
        addUndirectedEdge(candidate, nodeIdx, pIdx, out.nodes);

        std::vector<Edge> mst = sparseMST(static_cast<int>(out.nodes.size()), candidate);
        if (mst.empty()) {
            out.gain = 0.0;
            out.edges = edges;
            out.nodes = nodes;
            return out;
        }

        const double oldW = totalWeight(edges);
        const double newW = totalWeight(mst);
        if (newW + 1e-9 >= oldW) {
            out.gain = 0.0;
            out.edges = edges;
            out.nodes = nodes;
            return out;
        }

        out.gain = oldW - newW;
        out.edges = std::move(mst);
        return out;
    }

    const Problem& prob_;
};

// =============================================================================
// class CCTopology
// 管理 Centroid Coincidence (CC) 對稱性操作：
//
// 對稱方式：
//   XX/180 (mirrorXX)：
//     上半區 (r,c) → 下半區 (rows-1-r, cols-1-c)，值不變。
//     = 180° 旋轉（上下翻轉 + 左右翻轉）。
//
//   XY/180 (applyXY180)：
//     同 180° 鏡像，但下半區把 devA ↔ devB 互換。
//     上面是 A → 下面對應位置變 B（反之亦然），其餘不變。
// =============================================================================
class CCTopology {
public:
    explicit CCTopology(const Problem& prob) : prob_(prob) {}

    // =========================================================================
    // makeInitialPlacement
    // 依論文精神，讓上半區的 device 順序盡量讓相鄰裝置 share source/drain。
    // 然後再做 XX/180 鏡像到下半區。
    // =========================================================================
    Placement makeInitialPlacement() const {
        Placement p;
        p.grid.assign(prob_.rows, std::vector<int>(prob_.cols, -1));

        const int halfRows = prob_.rows / 2;
        std::vector<int> seq = buildHalfSequence();

        int idx = 0;
        for (int r = 0; r < halfRows; ++r) {
            for (int c = 0; c < prob_.cols; ++c) {
                if (idx < static_cast<int>(seq.size())) {
                    p.grid[r][c] = seq[idx++];
                }
            }
        }

        mirrorXX(p);
        return p;
    }

    // =========================================================================
    // makeRandomInitialPlacement
    // 與 makeInitialPlacement 相同的 block 順序，但對上半區每一列的 cell
    // 做隨機 shuffle，產生不同的初始解。仍滿足 CC（因為鏡像）。
    // =========================================================================
    Placement makeRandomInitialPlacement(std::mt19937& rng) const {
        Placement p;
        p.grid.assign(prob_.rows, std::vector<int>(prob_.cols, -1));

        const int halfRows = prob_.rows / 2;
        std::vector<int> seq = buildHalfSequence();

        int idx = 0;
        for (int r = 0; r < halfRows; ++r) {
            for (int c = 0; c < prob_.cols; ++c) {
                if (idx < static_cast<int>(seq.size())) {
                    p.grid[r][c] = seq[idx++];
                }
            }
        }

        // 對上半區每一列做隨機 shuffle
        for (int r = 0; r < halfRows; ++r) {
            std::shuffle(p.grid[r].begin(), p.grid[r].end(), rng);
        }

        mirrorXX(p);
        return p;
    }

    // =========================================================================
    // isCC
    // 驗證所有裝置的質心（row 平均, col 平均）是否一致。
    // =========================================================================
    bool isCC(const Placement& p) const {
        std::map<int, std::vector<std::pair<double, double>>> locs;
        for (int r = 0; r < prob_.rows; ++r) {
            for (int c = 0; c < prob_.cols; ++c) {
                int d = p.grid[r][c];
                if (d >= 0) locs[d].push_back(std::make_pair(static_cast<double>(r), static_cast<double>(c)));
            }
        }
        if (locs.empty()) return false;

        std::pair<double, double> ref;
        bool hasRef = false;
        for (const auto& kv : locs) {
            const auto& vec = kv.second;
            double sr = 0.0, sc = 0.0;
            for (const auto& rc : vec) {
                sr += rc.first;
                sc += rc.second;
            }
            std::pair<double, double> cen = { sr / static_cast<double>(vec.size()), sc / static_cast<double>(vec.size()) };
            if (!hasRef) {
                ref = cen;
                hasRef = true;
            }
            else if (!util::almostEqual(ref.first, cen.first) ||
                !util::almostEqual(ref.second, cen.second)) {
                return false;
            }
        }
        return true;
    }

    // =========================================================================
    // perturbMultiple (論文 Algorithm 1)
    // 多候選解擾動：一次隨機 swap 產生多個拓撲變體。
    //   (1) 隨機在上半區選兩個不同裝置的 cell swap。
    //   (2) 產生 XX/180 鏡像解（1 個）。
    //   (3) 對所有 equal-unit pair 各產生一個 XY/180 變體。
    //   (4) 過濾通過 CC 檢查的解，去重後回傳。
    //   若多次嘗試都找不到合法 swap，回傳空集。
    // =========================================================================
    std::vector<Placement> perturbMultiple(const Placement& cur, std::mt19937& rng) const {
        const int halfRows = prob_.rows / 2;

        std::vector<std::pair<int, int>> cells;
        for (int r = 0; r < halfRows; ++r) {
            for (int c = 0; c < prob_.cols; ++c) {
                cells.push_back({ r, c });
            }
        }
        if (cells.size() < 2) return {};

        const auto eqPairs = equalUnitPairs();

        const int maxAttempts = std::min(5000, std::max(200, static_cast<int>(cells.size() * cells.size())));
        std::uniform_int_distribution<int> dist(0, static_cast<int>(cells.size()) - 1);

        for (int attempt = 0; attempt < maxAttempts; ++attempt) {
            int i = dist(rng);
            int j = dist(rng);
            if (i == j) continue;

            const int r1 = cells[i].first, c1 = cells[i].second;
            const int r2 = cells[j].first, c2 = cells[j].second;
            if (cur.grid[r1][c1] < 0 && cur.grid[r2][c2] < 0) continue;
            if (cur.grid[r1][c1] == cur.grid[r2][c2]) continue;

            // 在上半區做 swap，得到 base
            Placement base = cur;
            std::swap(base.grid[r1][c1], base.grid[r2][c2]);

            std::vector<Placement> results;

            // (a) XX/180 變體
            Placement solXX = base;
            mirrorXX(solXX);
            if (isCC(solXX)) results.push_back(solXX);

            // (b) 所有 equal-unit pair 的 XY/180 變體
            for (const auto& pr : eqPairs) {
                Placement solXY = base;
                applyXY180(solXY, pr.first, pr.second);
                if (isCC(solXY)) results.push_back(solXY);
            }

            if (!results.empty()) {
                dedup(results);
                return results;
            }
        }
        return {};
    }

private:
    // 兩種起始方式（S起/D起）只要有一種能 share 就給分
    int boundaryCompatibilityScore(int leftDev, int leftCol, int rightDev, int rightCol) const {
        const auto& L = prob_.devices[leftDev];
        const auto& R = prob_.devices[rightDev];
        // startWithS = true
        {
            bool leftIsS = (leftCol % 2 == 0);
            int leftNet = leftIsS ? L.net_d : L.net_s;
            bool rightIsS = (rightCol % 2 == 0);
            int rightNet = rightIsS ? R.net_s : R.net_d;
            if (leftNet == rightNet) return 1;
        }
        // startWithS = false
        {
            bool leftIsS = (leftCol % 2 != 0);
            int leftNet = leftIsS ? L.net_d : L.net_s;
            bool rightIsS = (rightCol % 2 != 0);
            int rightNet = rightIsS ? R.net_s : R.net_d;
            if (leftNet == rightNet) return 1;
        }
        return 0;
    }

    int exactInitialBreakForOrder(const std::vector<int>& order,
        const std::vector<int>& halfCnt) const {
        Placement p;
        p.grid.assign(prob_.rows, std::vector<int>(prob_.cols, -1));

        const int halfRows = prob_.rows / 2;
        int idx = 0;

        // 先把上半部按照 device block 順序連續放
        for (int d : order) {
            for (int k = 0; k < halfCnt[d]; ++k) {
                int r = idx / prob_.cols;
                int c = idx % prob_.cols;
                if (r >= halfRows) {
                    // 放不下，視為非法
                    return std::numeric_limits<int>::max();
                }
                p.grid[r][c] = d;
                ++idx;
            }
        }

        // 再做 XX/180 鏡射，得到完整初始 placement
        mirrorXX(p);

        // 用真正的 diffusion break 計數當評分
        return diffusionBreakCount(p);
    }

    int blockBoundaryShareScore(const std::vector<int>& order,
        const std::vector<int>& halfCnt) const {
        // tie-break 用：看 device block 與下一個 device block 的交界，
        // 若剛好落在同一 row 內，且 boundary net 可 share，則加分
        int pos = 0;
        int score = 0;

        for (int i = 0; i + 1 < static_cast<int>(order.size()); ++i) {
            int leftDev = order[i];
            int rightDev = order[i + 1];

            pos += halfCnt[leftDev];  // 下一個 block 的起點位置
            int startCol = pos % prob_.cols;

            // 若剛好在新的一列開頭，這個 block boundary 不形成水平相鄰，不計分
            if (startCol == 0) continue;

            int leftLastCol = (pos - 1) % prob_.cols;
            score += boundaryCompatibilityScore(leftDev, leftLastCol, rightDev, startCol);
        }

        return score;
    }

    std::vector<int> buildHalfSequence() const {
        // 每個 device 在上半部要放的 unit 數
        std::vector<int> halfCnt(prob_.devices.size(), 0);
        std::vector<int> devs;
        int totalHalfUnits = 0;

        for (int d = 0; d < static_cast<int>(prob_.devices.size()); ++d) {
            halfCnt[d] = prob_.devices[d].units / 2;
            if (halfCnt[d] > 0) {
                devs.push_back(d);
                totalHalfUnits += halfCnt[d];
            }
        }

        if (devs.empty()) return {};

        // 若 device 種類很多，factorial 可能變大；一般 analog group 通常不多，先直接枚舉
        std::vector<int> perm = devs;
        std::sort(perm.begin(), perm.end());

        std::vector<int> bestOrder = perm;
        int bestBreak = std::numeric_limits<int>::max();
        int bestShareScore = -1;

        do {
            int br = exactInitialBreakForOrder(perm, halfCnt);
            int share = blockBoundaryShareScore(perm, halfCnt);

            if (br < bestBreak || (br == bestBreak && share > bestShareScore)) {
                bestBreak = br;
                bestShareScore = share;
                bestOrder = perm;
            }
        } while (std::next_permutation(perm.begin(), perm.end()));

        // 依照最佳 device 順序，把每個 device 的 half units 連續展開
        std::vector<int> seq;
        seq.reserve(totalHalfUnits);
        for (int d : bestOrder) {
            for (int k = 0; k < halfCnt[d]; ++k) {
                seq.push_back(d);
            }
        }
        return seq;
    }

    int segLeftNet(int devIdx, int pos, bool startWithS) const {
        const auto& d = prob_.devices[devIdx];
        bool isS = (pos % 2 == 0) ? startWithS : !startWithS;
        return isS ? d.net_s : d.net_d;
    }

    int segRightNet(int devIdx, int pos, bool startWithS) const {
        const auto& d = prob_.devices[devIdx];
        bool isS = (pos % 2 == 0) ? startWithS : !startWithS;
        return isS ? d.net_d : d.net_s;
    }

    int leftTerminalNet(int devIdx, int col, bool startWithS) const {
        const auto& d = prob_.devices[devIdx];
        bool isS = (col % 2 == 0) ? startWithS : !startWithS;
        return isS ? d.net_s : d.net_d;
    }

    int rightTerminalNet(int devIdx, int col, bool startWithS) const {
        const auto& d = prob_.devices[devIdx];
        bool isS = (col % 2 == 0) ? startWithS : !startWithS;
        return isS ? d.net_d : d.net_s;
    }

    // Dummy 切斷 diffusion chain，每個連續段獨立選擇 S/D 起始方向
    int diffusionBreakCount(const Placement& p) const {
        int total = 0;
        for (int r = 0; r < prob_.rows; ++r) {
            int c = 0;
            while (c < prob_.cols) {
                if (p.grid[r][c] < 0) { ++c; continue; }
                int segStart = c;
                while (c < prob_.cols && p.grid[r][c] >= 0) ++c;
                int cntS = 0, cntD = 0;
                for (int k = segStart; k + 1 < c; ++k) {
                    const int pos = k - segStart;
                    const int leftDev  = p.grid[r][k];
                    const int rightDev = p.grid[r][k + 1];
                    if (segRightNet(leftDev, pos, true) != segLeftNet(rightDev, pos + 1, true))
                        ++cntS;
                    if (segRightNet(leftDev, pos, false) != segLeftNet(rightDev, pos + 1, false))
                        ++cntD;
                }
                total += std::min(cntS, cntD);
            }
        }
        return total;
    }

    std::set<std::pair<int, int>> equalUnitPairs() const {
        std::set<std::pair<int, int>> out;
        for (int a = 0; a < static_cast<int>(prob_.devices.size()); ++a) {
            for (int b = a + 1; b < static_cast<int>(prob_.devices.size()); ++b) {
                if (prob_.devices[a].units == prob_.devices[b].units) {
                    out.insert({ a, b });
                }
            }
        }
        return out;
    }

    void mirrorXX(Placement& p) const {
        const int halfRows = prob_.rows / 2;
        for (int r = 0; r < halfRows; ++r) {
            for (int c = 0; c < prob_.cols; ++c) {
                int rr = prob_.rows - 1 - r;
                int cc = prob_.cols - 1 - c;
                p.grid[rr][cc] = p.grid[r][c];
            }
        }
    }

    void applyXY180(Placement& p, int devA, int devB) const {
        const int halfRows = prob_.rows / 2;
        for (int r = 0; r < halfRows; ++r) {
            for (int c = 0; c < prob_.cols; ++c) {
                int rr = prob_.rows - 1 - r;
                int cc = prob_.cols - 1 - c;
                int top = p.grid[r][c];
                if (top == devA) p.grid[rr][cc] = devB;
                else if (top == devB) p.grid[rr][cc] = devA;
                else p.grid[rr][cc] = top;
            }
        }
    }

    static void dedup(std::vector<Placement>& ps) {
        std::vector<Placement> uniq;
        for (const auto& p : ps) {
            bool seen = false;
            for (const auto& q : uniq) {
                if (p == q) {
                    seen = true;
                    break;
                }
            }
            if (!seen) uniq.push_back(p);
        }
        ps.swap(uniq);
    }

    const Problem& prob_;
};

// =============================================================================
// 輔助輸出函式（前向宣告，供 INTERACTIVE_DEBUG 使用）
// =============================================================================
static std::string cellName(int d);
static void printPlacement(const Placement& p);
static void printObjectives(const Objectives& o);

// =============================================================================
// class MultiObjectiveOptimizer
// 多目標模擬退火。維護 Pareto archive，溫度下降中不斷擾動＋接受＋更新。
//
// 流程（run，論文 Algorithm 1）：
//   (1) 初始配置 → 評估 → 加入 archive。
//   (2) 溫度迴圈（Tmax → Tmin，每次 *= alpha）：
//       每個溫度做 iterPerTemp 次：
//         a. perturbMultiple 產生多候選（XX/180 + 所有 XY/180 變體）。
//         b. 評估 + 過濾硬約束 → 保留非支配解 = new-pts。
//         c. AMOSA 三種 Case 決定是否更新 cur：
//            Case 3: 有候選支配 cur → 直接接受。
//            Case 1: cur 支配部分候選 → 從非支配候選以機率接受。
//            Case 2: 全部互不支配 → 隨機選一個以機率接受。
//         d. 所有候選嘗試加入 archive。
//   (3) 最終非支配過濾，回傳 archive。
// =============================================================================
class MultiObjectiveOptimizer {
public:
    struct Config {
        double Tmax = 100.0;   // 初始溫度
        double Tmin = 1e-7;    // 最低溫度
        double alpha = 0.37;   // 衰減係數
        int iterPerTemp = 20;  // 每溫度迭代次數
        int maxDiffusionBreak = std::numeric_limits<int>::max(); // 硬約束
        int maxDummyCount = std::numeric_limits<int>::max();     // 硬約束
        int numInitialPlacements = 1; // 要嘗試的初始解數量（第 1 個為確定性，其餘隨機）
        int maxThreads = 1;               // 平行執行緒數上限
    };

    MultiObjectiveOptimizer(const Problem& prob, const Config& cfg)
        : prob_(prob), cfg_(cfg), topo_(prob), eval_(prob) {
        // 自動調整 maxDummyCount：不可低於陣列固有的 dummy 數量
        const int inherentDummies = prob_.rows * prob_.cols - prob_.totalUnits();
        if (inherentDummies > 0 && cfg_.maxDummyCount < inherentDummies) {
            cfg_.maxDummyCount = inherentDummies;
        }
    }

    // =========================================================================
    // run：執行優化，回傳 Pareto archive。
    // 對 numInitialPlacements 個初始解各自跑一輪完整 SA，
    // 第 0 個是確定性初始解，其餘是隨機 shuffle 變體。
    // 使用多執行緒平行處理，執行緒數上限由 maxThreads 控制。
    // 每個執行緒維護自己的 local archive，最後合併做非支配過濾。
    // =========================================================================
    std::vector<Placement> run() {
        archive_.clear();

        const int numStarts = std::max(1, cfg_.numInitialPlacements);
        const int maxThr = std::max(1, cfg_.maxThreads);

        // 為每個 start 預先產生初始配置（主執行緒中產生，避免 rng 競爭）
        std::vector<Placement> initialPlacements(numStarts);
        {
            // 第 0 個用確定性初始解
            initialPlacements[0] = topo_.makeInitialPlacement();
            initialPlacements[0].obj = eval_.evaluate(initialPlacements[0]);
            // 其餘用隨機 shuffle
            for (int i = 1; i < numStarts; ++i) {
                initialPlacements[i] = topo_.makeRandomInitialPlacement(util::rng());
                initialPlacements[i].obj = eval_.evaluate(initialPlacements[i]);
            }
        }

        // 為每個 start 產生獨立的 RNG seed
        std::vector<unsigned> seeds(numStarts);
        for (int i = 0; i < numStarts; ++i) {
            seeds[i] = static_cast<unsigned>(util::rng()());
        }

        // 存放每個 start 的 local archive
        std::vector<std::vector<Placement>> localArchives(numStarts);

        // 用 semaphore 模式控制同時執行緒數
        std::mutex coutMtx;       // 保護 stdout
        std::mutex semMtx;
        std::condition_variable semCv;
        int runningCount = 0;

        std::vector<std::thread> threads;
        threads.reserve(numStarts);

        for (int startIdx = 0; startIdx < numStarts; ++startIdx) {
            // 等待執行緒槽位
            {
                std::unique_lock<std::mutex> lk(semMtx);
                semCv.wait(lk, [&]{ return runningCount < maxThr; });
                ++runningCount;
            }

            threads.emplace_back([&, startIdx]() {
                // 每個執行緒有自己的 RNG
                std::mt19937 localRng(seeds[startIdx]);

                Placement cur = initialPlacements[startIdx];
                std::vector<Placement> localArc;
                localArc.push_back(cur);

#ifdef INTERACTIVE_DEBUG
                int globalIter = 0;
#endif

                // 溫度下降迴圈
                double temp = cfg_.Tmax;
                while (temp > cfg_.Tmin) {
                    for (int it = 0; it < cfg_.iterPerTemp; ++it) {
                        // (a) 擾動產生多候選解 (論文 Algorithm 1)
                        auto rawPts = topo_.perturbMultiple(cur, localRng);
                        if (rawPts.empty()) {
#ifdef INTERACTIVE_DEBUG
                            ++globalIter;
                            std::cout << "\n===== Iter " << globalIter
                                      << " | Temp=" << temp
                                      << " | perturbMultiple FAILED (SKIP) =====\n";
                            std::cout << "[Current]\n";
                            printPlacement(cur);
                            printObjectives(cur.obj);
                            std::cout << "Press 'n' + Enter to continue...\n";
                            { std::string ln; std::getline(std::cin, ln); }
#endif
                            continue;
                        }

                        // (b) 評估 + 過濾硬約束
                        std::vector<Placement> newPts;
                        for (auto& cand : rawPts) {
                            cand.obj = eval_.evaluate(cand);
                            if (cand.obj.diffusionBreak > cfg_.maxDiffusionBreak) continue;
                            if (cand.obj.dummyCount > cfg_.maxDummyCount) continue;
                            newPts.push_back(cand);
                        }

                        // (c) 候選內保留非支配解
                        keepOnlyNondominated(newPts);
                        if (newPts.empty()) continue;

#ifdef INTERACTIVE_DEBUG
                        Placement curBefore = cur;
#endif

                        // (d) AMOSA 三種 Case 更新 cur
                        auto result = updateCurrentAMOSA(cur, newPts, temp, localArc, localRng);

                        // (e) 更新 archive：所有候選解嘗試加入
                        for (const auto& np : newPts) {
                            updateArchiveSingle(localArc, np);
                        }

#ifdef INTERACTIVE_DEBUG
                        ++globalIter;
                        std::cout << "\n===== Iter " << globalIter
                                  << " | Temp=" << temp
                                  << " | newPts=" << newPts.size()
                                  << " | archive=" << localArc.size()
                                  << " =====\n";
                        std::cout << "[Current BEFORE]\n";
                        printPlacement(curBefore);
                        printObjectives(curBefore.obj);
                        std::cout << "\n[Candidates] " << newPts.size() << " nondominated\n";
                        for (int fi = 0; fi < static_cast<int>(newPts.size()); ++fi) {
                            std::cout << "  #" << fi + 1 << "\n";
                            printPlacement(newPts[fi]);
                            printObjectives(newPts[fi].obj);
                        }
                        std::cout << "\n[Decision] " << result.category
                                  << " | acceptProb=" << result.acceptProb
                                  << " | accepted=" << (result.accepted ? "YES" : "NO") << "\n";
                        if (result.accepted) {
                            std::cout << "[Current AFTER]\n";
                            printPlacement(cur);
                            printObjectives(cur.obj);
                        }
                        std::cout << "Press 'n' + Enter to continue...\n";
                        { std::string ln; std::getline(std::cin, ln); }
#endif
                    }
                    {
                        std::lock_guard<std::mutex> lk(coutMtx);
                        std::cout << "Start " << startIdx + 1
                                  << " Temp = " << temp
                                  << ", Local archive size = " << localArc.size() << "\n";
                    }
                    temp *= cfg_.alpha;
                }

                keepOnlyNondominated(localArc);
                localArchives[startIdx] = std::move(localArc);

                // 釋放執行緒槽位
                {
                    std::lock_guard<std::mutex> lk(semMtx);
                    --runningCount;
                }
                semCv.notify_one();
            });
        }

        // 等待所有執行緒完成
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }

        // 合併所有 local archive
        for (const auto& la : localArchives) {
            archive_.insert(archive_.end(), la.begin(), la.end());
        }

        // 最終非支配過濾 + 去重
        keepOnlyNondominated(archive_);
        removeDuplicatePlacements(archive_);
        return archive_;
    }

private:
    // =========================================================================
    // thread-safe 隨機輔助（使用 local rng）
    // =========================================================================
    template <typename T>
    static const T& randomChoiceLocal(const std::vector<T>& v, std::mt19937& rng) {
        std::uniform_int_distribution<int> dist(0, static_cast<int>(v.size()) - 1);
        return v[dist(rng)];
    }

    static bool probabilityLocal(double p, std::mt19937& rng) {
        p = std::max(0.0, std::min(1.0, p));
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        return dist(rng) <= p;
    }

    // =========================================================================
    // local archive 版本的 SA 輔助函式（不碰 archive_ 成員）
    // =========================================================================
    static ArchiveRange collectRangesLocal(const std::vector<Placement>& archive,
                                           const std::vector<Placement>& extra) {
        ArchiveRange r;
        for (const auto& x : archive) r.update(x.obj);
        for (const auto& x : extra) r.update(x.obj);
        return r;
    }

    static double dominationAmountStatic(const Placement& a, const Placement& b,
                                          const ArchiveRange& rg) {
        double v = 0.0;
        v += std::fabs(a.obj.invDispersion - b.obj.invDispersion) /
            rg.range(rg.invDispersionMin, rg.invDispersionMax);
        v += std::fabs(a.obj.lde - b.obj.lde) / rg.range(rg.ldeMin, rg.ldeMax);
        v += std::fabs(a.obj.routing - b.obj.routing) / rg.range(rg.routingMin, rg.routingMax);
        return v;
    }

    static double acceptanceProbabilityLocal(const Placement& cur,
                                              const std::vector<Placement>& newPts,
                                              double temp,
                                              const std::vector<Placement>& archive) {
        ArchiveRange rg = collectRangesLocal(archive, newPts);
        double sumDom = 0.0;
        int count = 0;

        for (const auto& np : newPts) {
            if (dominates(cur, np)) {
                sumDom += dominationAmountStatic(cur, np, rg);
                count++;
            }
        }
        for (const auto& a : archive) {
            for (const auto& np : newPts) {
                if (dominates(a, np)) {
                    sumDom += dominationAmountStatic(a, np, rg);
                    count++;
                }
            }
        }

        if (count == 0) return 1.0;
        const double domAvg = sumDom / count;
        return 1.0 / (1.0 + std::exp(domAvg / std::max(1e-12, temp)));
    }

    struct UpdateResult {
        std::string category;   // "case3_dominating", "case1_accept", "case1_reject", "case2_accept", "case2_reject"
        double acceptProb = 0.0;
        bool accepted = false;
    };

    // =========================================================================
    // updateCurrentAMOSA (論文 Algorithm 1 三種 Case)
    // 多候選解 vs cur 的 AMOSA 接受邏輯：
    //   k  = newPts 總數
    //   k1 = 被 cur 支配的 newPts 數量
    //
    //   Case 3: 有候選解支配 cur → 從支配 cur 的解中隨機選一個，直接接受
    //   Case 1: k1 > 0 且 k1 < k（cur 支配部分）→ 從不被 cur 支配的解中
    //           隨機選一個，以 AMOSA 機率接受
    //   Case 2: k1 == 0（cur 與所有候選互不支配）→ 隨機選一個，
    //           以 AMOSA 機率接受
    // =========================================================================
    static UpdateResult updateCurrentAMOSA(Placement& cur,
                                            const std::vector<Placement>& newPts,
                                            double temp,
                                            const std::vector<Placement>& archive,
                                            std::mt19937& rng) {
        UpdateResult result;

        // 分類候選解
        std::vector<const Placement*> dominatingCur;  // 支配 cur 的
        std::vector<const Placement*> dominatedByCur;  // 被 cur 支配的
        std::vector<const Placement*> nondom;           // 與 cur 互不支配的

        for (const auto& np : newPts) {
            if (dominates(np, cur))       dominatingCur.push_back(&np);
            else if (dominates(cur, np))  dominatedByCur.push_back(&np);
            else                          nondom.push_back(&np);
        }

        // Case 3: 有候選解支配 cur → 直接接受
        if (!dominatingCur.empty()) {
            std::uniform_int_distribution<int> dist(0, static_cast<int>(dominatingCur.size()) - 1);
            cur = *dominatingCur[dist(rng)];
            result.category = "case3_dominating";
            result.acceptProb = 1.0;
            result.accepted = true;
            return result;
        }

        int k1 = static_cast<int>(dominatedByCur.size());
        int k  = static_cast<int>(newPts.size());

        if (k1 > 0 && k1 < k) {
            // Case 1: cur 支配部分候選 → 從不被 cur 支配的解中選
            double prob = calculateAmosaProb(cur, newPts, temp, archive);
            result.acceptProb = prob;
            if (probabilityLocal(prob, rng)) {
                std::uniform_int_distribution<int> dist(0, static_cast<int>(nondom.size()) - 1);
                cur = *nondom[dist(rng)];
                result.category = "case1_accept";
                result.accepted = true;
            } else {
                result.category = "case1_reject";
                result.accepted = false;
            }
        } else {
            // Case 2: k1 == 0, cur 與所有候選互不支配 → 隨機選一個
            double prob = calculateAmosaProb(cur, newPts, temp, archive);
            result.acceptProb = prob;
            if (probabilityLocal(prob, rng)) {
                std::uniform_int_distribution<int> dist(0, static_cast<int>(newPts.size()) - 1);
                cur = newPts[dist(rng)];
                result.category = "case2_accept";
                result.accepted = true;
            } else {
                result.category = "case2_reject";
                result.accepted = false;
            }
        }
        return result;
    }

    // =========================================================================
    // calculateAmosaProb (論文公式 (2))
    // 計算 AMOSA 接受機率：
    //   Δdom_avg = (Σ domination amounts) / count
    //   prob = 1 / (1 + exp(Δdom_avg / T))
    //
    //   domination amounts 來自：
    //     k1: cur 支配 newPts 中的解的支配量
    //     k4: archive 中的解支配 newPts 中的解的支配量
    // =========================================================================
    static double calculateAmosaProb(const Placement& cur,
                                      const std::vector<Placement>& newPts,
                                      double temp,
                                      const std::vector<Placement>& archive) {
        ArchiveRange rg = collectRangesLocal(archive, newPts);
        rg.update(cur.obj);

        double sumDom = 0.0;
        int count = 0;

        // k1 部分：cur 支配 newPts 的量
        for (const auto& np : newPts) {
            if (dominates(cur, np)) {
                sumDom += dominationAmountStatic(cur, np, rg);
                ++count;
            }
        }

        // k4 部分：archive 中的解支配 newPts 的量
        for (const auto& a : archive) {
            for (const auto& np : newPts) {
                if (dominates(a, np)) {
                    sumDom += dominationAmountStatic(a, np, rg);
                    ++count;
                }
            }
        }

        if (count == 0) return 1.0;
        const double domAvg = sumDom / count;
        return 1.0 / (1.0 + std::exp(domAvg / std::max(1e-12, temp)));
    }

    // =========================================================================
    // updateArchiveSingle
    // 將單一候選加入 archive：
    //   - 若候選被 archive 中任何解支配 → 不加入
    //   - 否則加入，並移除被候選支配的舊解
    //   - 若 grid 已存在於 archive 中 → 不重複加入
    // =========================================================================
    static void updateArchiveSingle(std::vector<Placement>& archive,
                                     const Placement& cand) {
        // 檢查是否已存在
        for (const auto& a : archive) {
            if (a.grid == cand.grid) return;
        }
        // 檢查是否被支配
        for (const auto& a : archive) {
            if (dominates(a, cand)) return;
        }
        // 移除被 cand 支配的舊解
        std::vector<Placement> kept;
        kept.reserve(archive.size());
        for (const auto& a : archive) {
            if (!dominates(cand, a)) {
                kept.push_back(a);
            }
        }
        kept.push_back(cand);
        archive.swap(kept);
    }

    // =========================================================================
    // dominates
    // a 支配 b：所有目標 a <= b 且至少一個 a < b（含容差）。
    // 只比較三個連續目標：invDispersion, lde, routing。
    // =========================================================================
    static bool dominates(const Objectives& a, const Objectives& b) {
        bool strict = false;
        if (a.invDispersion > b.invDispersion + 1e-12) return false;
        if (a.lde > b.lde + 1e-12) return false;
        if (a.routing > b.routing + 1e-12) return false;
        if (a.invDispersion + 1e-12 < b.invDispersion) strict = true;
        if (a.lde + 1e-12 < b.lde) strict = true;
        if (a.routing + 1e-12 < b.routing) strict = true;
        return strict;
    }

    static bool dominates(const Placement& a, const Placement& b) {
        return dominates(a.obj, b.obj);
    }

    // =========================================================================
    // keepOnlyNondominated
    // 移除被支配的解，只保留 Pareto 層。O(n²)。
    // =========================================================================
    static void keepOnlyNondominated(std::vector<Placement>& vec) {
        // 先去除 grid 完全相同的重複，避免相同解互不支配而全部留下
        removeDuplicatePlacements(vec);

        std::vector<Placement> out;
        for (int i = 0; i < static_cast<int>(vec.size()); ++i) {
            bool dom = false;
            for (int j = 0; j < static_cast<int>(vec.size()); ++j) {
                if (i == j) continue;
                if (dominates(vec[j], vec[i])) {
                    dom = true;
                    break;
                }
            }
            if (!dom) out.push_back(vec[i]);
        }
        vec.swap(out);
    }

    // =========================================================================
    // removeDuplicatePlacements
    // 移除 grid 完全相同的重複配置。
    // =========================================================================
    static void removeDuplicatePlacements(std::vector<Placement>& vec) {
        std::vector<Placement> out;
        for (const auto& p : vec) {
            bool seen = false;
            for (const auto& q : out) {
                if (p.grid == q.grid) {
                    seen = true;
                    break;
                }
            }
            if (!seen) out.push_back(p);
        }
        vec.swap(out);
    }

    const Problem& prob_;
    Config cfg_;
    CCTopology topo_;             // 對稱拓撲操作
    Evaluator eval_;              // 目標值評估
    std::vector<Placement> archive_; // Pareto 非支配解集合
};

// =============================================================================
// 輔助輸出函式
// =============================================================================

// 裝置索引 → 顯示字元：-1 → "."，0 → "A"，1 → "B"，...
static std::string cellName(int d) {
    if (d < 0) return "d";
    return std::string(1, static_cast<char>('A' + d));
}

// 印出配置 grid
static void printPlacement(const Placement& p) {
    for (const auto& row : p.grid) {
        for (int x : row) {
            std::cout << std::setw(2) << cellName(x) << ' ';
        }
        std::cout << '\n';
    }
}

// 印出目標值
static void printObjectives(const Objectives& o) {
    std::cout << "  invDispersion = " << o.invDispersion << "\n";
    std::cout << "  LDE           = " << o.lde << "\n";
    std::cout << "  routing       = " << o.routing << "\n";
    std::cout << "  diffBreak     = " << o.diffusionBreak << "\n";
    std::cout << "  dummyCount    = " << o.dummyCount << "\n";
}

// =============================================================================
// main
// 定義問題（裝置、網路）、設定長寬比 K 自動計算陣列大小、
// 設定參數、執行優化、印出結果。
// =============================================================================
int main() {
    Problem prob;

    // 7 個 net（索引 0~6）
    prob.nets = {
        {"S"},   // 0
        {"1"},   // 1
        {"2"},   // 2
        {"3"},   // 3
        {"4"},   // 4
        {"5"},   // 5
        {"6"}    // 6
    };

    // 4 個裝置：{名稱, 單元數, net_s, net_d, net_g}
    prob.devices = {
        // 0.79 - 68
     //   {"A", 10, 0, 1, 5},
     //   {"B", 10, 0, 2, 5},
	    //{"C", 10, 0, 3, 5},
	    //{"D", 10, 0, 4, 5}

        // 0.8 - 51
        // 0.79 - 43
        {"A", 8, 0, 1, 5},
        {"B", 8, 0, 2, 5},
        {"C", 8, 0, 3, 5},
        {"D", 8, 0, 4, 5}

        // 0.79 - 74
  //      {"A", 6, 0, 1, 5},
  //      {"B", 6, 0, 2, 5},
  //      {"C", 6, 0, 3, 5},
		//{"D", 6, 0, 4, 5}

        // 0.79 - 141
        // 0.8 - 154
  //      {"A", 4, 0, 1, 5},
  //      {"B", 4, 0, 2, 5},
  //      {"C", 4, 0, 3, 5},
		//{"D", 4, 0, 4, 5}

        // 24
        //{"A", 2, 0, 1, 5},
        //{"B", 2, 0, 2, 5},
        //{"C", 2, 0, 3, 5},
        //{"D", 2, 0, 4, 5}
    };

    // 長寬比 K = cols / rows（可為小數）
    const double K = 2.0;
    prob.computeGridSize(K);
    std::cout << "Grid size: " << prob.rows << " x " << prob.cols
              << " (K=" << K << ", total=" << prob.totalUnits()
              << ", dummy=" << (prob.rows * prob.cols - prob.totalUnits()) << ")\n";

    // 優化參數
    MultiObjectiveOptimizer::Config cfg;
    cfg.Tmax = 100.0;
    cfg.Tmin = 1e-7;
    cfg.alpha = 0.79;
    cfg.iterPerTemp = 100;
    cfg.maxDiffusionBreak = 0;
    cfg.maxDummyCount = INT_MAX;
    cfg.numInitialPlacements = 1;  // 嘗試 2 個不同初始解
    cfg.maxThreads = 8;              // 最多同時 2 個執行緒

#ifdef INTERACTIVE_DEBUG
    cfg.numInitialPlacements = 1;
    cfg.maxThreads = 1;
    std::cout << "[INTERACTIVE_DEBUG] Single-thread mode forced.\n";
#endif

    // 執行優化
    MultiObjectiveOptimizer opt(prob, cfg);
    auto archive = opt.run();

    // 印出 Pareto archive
    std::cout << "Pareto archive size = " << archive.size() << "\n\n";
    for (int i = 0; i < static_cast<int>(archive.size()); ++i) {
        std::cout << "Solution #" << i + 1 << "\n";
        printPlacement(archive[i]);
        printObjectives(archive[i].obj);
        std::cout << "-----------------------------\n";
    }

    return 0;
}
