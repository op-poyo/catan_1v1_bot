// catan1v1 core: a two-player Catan engine (Colonist 1v1 rules) and a batched Gumbel tree search, behind a C ABI.
// Board indices, the state layout and the observation layout are fixed interfaces shared with our trained nets.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace cc {

// ---------------------------------------------------------------------------------------------------------------
// sizes, action ids, phases
constexpr int TILES = 19, NODES = 54, EDGES = 72, RES = 5, DEVS = 5, PORTS = 9, COAST = 30;
constexpr int DESERT = 5, ANY_PORT = 5;
enum Dev { KNIGHT = 0, VP = 1, ROADS = 2, PLENTY = 3, MONOPOLY = 4 };
enum Act {
  SETTLE = 0, CITY = 54, ROAD = 108, ROBBER = 180, BUYDEV = 199, TRADE = 200, PLAY_KNIGHT = 220,
  PLAY_ROADS = 221, PLAY_PLENTY = 222, PLAY_MONO = 237, ROLL = 242, END = 243, DISCARD = 244, NUM_ACTIONS = 249
};
enum Phase : int8_t { SETUP_SETTLE = 0, SETUP_ROAD = 1, PRE_ROLL = 2, MAIN = 3, DISCARDING = 4, MOVE_ROBBER = 5,
                      FREE_ROAD = 6, OVER = 7 };

constexpr int NODE_F = 38, EDGE_F = 8, TILE_F = 28, GLOB_F = 230, PRIV_F = 21;
constexpr int OBS = NODES * NODE_F + EDGES * EDGE_F + TILES * TILE_F + GLOB_F;
constexpr int INFO = 8, FINAL = INFO + NODES + EDGES, CFG_N = 8;

const int8_t ROAD_COST[RES] = {1, 1, 0, 0, 0};  // brick, wood, sheep, wheat, ore
const int8_t SETTLE_COST[RES] = {1, 1, 1, 1, 0};
const int8_t CITY_COST[RES] = {0, 0, 0, 2, 3};
const int8_t DEV_COST[RES] = {0, 0, 1, 1, 1};
const int8_t* const COSTS[4] = {ROAD_COST, SETTLE_COST, CITY_COST, DEV_COST};
const int COST_SIZE[4] = {2, 4, 5, 3};
const int DECK0[DEVS] = {14, 5, 2, 2, 2};
const int8_t WAYS[11] = {1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};  // ways to roll 2..12 with two dice
inline int pips(int number) { return number < 2 || number == 7 || number > 12 ? 0 : 6 - std::abs(7 - number); }
inline int number_slot(int number) { return number < 7 ? number - 2 : number - 3; }

// ---------------------------------------------------------------------------------------------------------------
// random numbers (splitmix64)
inline uint64_t rnd(uint64_t& s) {
  s += 0x9E3779B97F4A7C15ULL;
  uint64_t x = s;
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}
inline double rnd01(uint64_t& s) { return (double)(rnd(s) >> 11) * 0x1.0p-53; }
inline double rnd_open(uint64_t& s) { return ((double)(rnd(s) >> 11) + 0.5) * 0x1.0p-53; }
inline int rnd_below(uint64_t& s, int n) { return (int)(((rnd(s) >> 32) * (uint64_t)n) >> 32); }
template <class X> void shuffle(X* a, int n, uint64_t& s) {
  for (int i = n - 1; i > 0; i--) std::swap(a[i], a[rnd_below(s, i + 1)]);
}
inline uint64_t seeded(uint64_t seed, uint64_t salt) {
  uint64_t s = seed * 0x9E3779B97F4A7C15ULL + salt;
  rnd(s);
  return s;
}

// ---------------------------------------------------------------------------------------------------------------
// board graph: tiles in axial rows, corners and sides numbered in first-seen order (pointy-top hexes)
struct Graph {
  int8_t tile_node[TILES][6];
  int8_t node_tile[NODES][3], node_ntile[NODES];
  int8_t node_adj[NODES][3], node_edge[NODES][3], node_deg[NODES];
  int8_t edge_node[EDGES][2], edge_ntile[EDGES];
  int8_t tile_adj[TILES][6], tile_deg[TILES];
  double tile_xy[TILES][2], node_xy[NODES][2];
  int8_t coast[COAST];
  int8_t plenty[15][2];
  int8_t give[20], get[20];
  Graph() {
    const int cx[6] = {0, 1, 1, 0, -1, -1}, cy[6] = {-2, -1, 1, 2, 1, -1};  // corner offsets: x in sqrt3/2, y in 1/2
    std::map<std::pair<int, int>, int> corner;
    int t = 0;
    for (int r = -2; r <= 2; r++)
      for (int q = -2; q <= 2; q++) {
        if (std::abs(q + r) > 2) continue;
        const int X = 2 * q + r, Y = 3 * r;
        tile_xy[t][0] = X * std::sqrt(3.0) / 2;
        tile_xy[t][1] = Y / 2.0;
        for (int k = 0; k < 6; k++) {
          auto key = std::make_pair(X + cx[k], Y + cy[k]);
          auto it = corner.find(key);
          int n = it == corner.end() ? (int)corner.size() : it->second;
          if (it == corner.end()) {
            corner[key] = n;
            node_xy[n][0] = key.first * std::sqrt(3.0) / 2;
            node_xy[n][1] = key.second / 2.0;
          }
          tile_node[t][k] = (int8_t)n;
        }
        t++;
      }
    std::memset(node_ntile, 0, sizeof node_ntile);
    std::memset(node_deg, 0, sizeof node_deg);
    std::memset(edge_ntile, 0, sizeof edge_ntile);
    std::memset(tile_deg, 0, sizeof tile_deg);
    for (t = 0; t < TILES; t++)
      for (int k = 0; k < 6; k++) {
        const int n = tile_node[t][k];
        node_tile[n][node_ntile[n]++] = (int8_t)t;
      }
    std::map<std::pair<int, int>, int> side;
    for (t = 0; t < TILES; t++)
      for (int k = 0; k < 6; k++) {
        const int a = tile_node[t][k], b = tile_node[t][(k + 1) % 6];
        const std::pair<int, int> key(a < b ? a : b, a < b ? b : a);
        auto it = side.find(key);
        int e = it == side.end() ? (int)side.size() : it->second;
        if (it == side.end()) {
          side[key] = e;
          edge_node[e][0] = (int8_t)key.first;
          edge_node[e][1] = (int8_t)key.second;
        }
        edge_ntile[e]++;
      }
    for (int e = 0; e < EDGES; e++)
      for (int j = 0; j < 2; j++) {
        const int a = edge_node[e][j], b = edge_node[e][1 - j];
        node_adj[a][node_deg[a]] = (int8_t)b;
        node_edge[a][node_deg[a]++] = (int8_t)e;
      }
    for (int a = 0; a < TILES; a++)
      for (int b = 0; b < TILES; b++) {
        int shared = 0;
        for (int i = 0; i < 6; i++)
          for (int j = 0; j < 6; j++) shared += tile_node[a][i] == tile_node[b][j];
        if (a != b && shared == 2) tile_adj[a][tile_deg[a]++] = (int8_t)b;
      }
    std::vector<std::pair<double, int>> rim;
    for (int e = 0; e < EDGES; e++)
      if (edge_ntile[e] == 1) {
        const int a = edge_node[e][0], b = edge_node[e][1];
        double ang = std::atan2(node_xy[a][1] + node_xy[b][1], node_xy[a][0] + node_xy[b][0]);
        rim.push_back({ang > M_PI - 1e-9 ? ang - 2 * M_PI : ang, e});  // start just past due west
      }
    std::sort(rim.begin(), rim.end());
    for (int i = 0; i < COAST; i++) coast[i] = (int8_t)rim[i].second;
    int k = 0;
    for (int a = 0; a < RES; a++)
      for (int b = a; b < RES; b++) plenty[k][0] = (int8_t)a, plenty[k++][1] = (int8_t)b;
    k = 0;
    for (int g = 0; g < RES; g++)
      for (int h = 0; h < RES; h++)
        if (g != h) give[k] = (int8_t)g, get[k++] = (int8_t)h;
  }
};
const Graph& G() {
  static const Graph g;
  return g;
}
inline int trade_id(int give, int get) { return give * 4 + (get < give ? get : get - 1); }

// ---------------------------------------------------------------------------------------------------------------
// state
struct Rules {
  int32_t vp_to_win = 15, discard_limit = 9, friendly_robber = 1, friendly_min_vp = 3, dice_mode = 1,
          max_actions = 3000, port_offset_random = 1, auto_forced = 1;
};
Rules rules_from(const int32_t* c) {
  Rules r;
  if (c) {
    int32_t* f[CFG_N] = {&r.vp_to_win, &r.discard_limit, &r.friendly_robber, &r.friendly_min_vp,
                         &r.dice_mode, &r.max_actions, &r.port_offset_random, &r.auto_forced};
    for (int i = 0; i < CFG_N; i++) *f[i] = c[i];
  }
  return r;
}

// Colonist's balanced dice: a 36-card deck of rolls, damped for recent numbers and for 7s by who rolled them.
constexpr int DICE_MEMORY = 5, DICE_RESHUFFLE = 13;
struct Dice {
  int8_t left[11], cards, recent[DICE_MEMORY + 1], nrecent, recent_n[11], streak_who, streak, sevens[2], rolled[2];
  void reset() {
    std::memcpy(left, WAYS, 11);
    cards = 36;
    std::memset(recent, 0, sizeof recent);
    nrecent = 0;
    std::memset(recent_n, 0, sizeof recent_n);
    streak_who = -1;
    streak = 0;
    sevens[0] = sevens[1] = rolled[0] = rolled[1] = 0;
  }
  double seven_factor(int p) const {
    const int players = (rolled[0] || p == 0) + (rolled[1] || p == 1), all = sevens[0] + sevens[1];
    double f = 1.0;
    if (all >= players) f = 2.0 - (double)sevens[p] / all * players;
    f += 0.4 * streak * (streak_who == p ? -1.0 : 1.0);
    return std::min(2.0, std::max(0.0, f));
  }
  void weights(int p, double* w) const {
    const bool fresh = cards < DICE_RESHUFFLE;
    for (int i = 0; i < 11; i++)
      w[i] = std::max(0.0, (fresh ? WAYS[i] / 36.0 : (double)left[i] / cards) * (1.0 - 0.34 * recent_n[i]));
    w[5] *= seven_factor(p);
  }
  void record(int p, int i) {
    if (cards < DICE_RESHUFFLE) std::memcpy(left, WAYS, 11), cards = 36;
    left[i]--;
    cards--;
    recent[nrecent++] = (int8_t)i;
    recent_n[i]++;
    if (nrecent > DICE_MEMORY) {
      recent_n[recent[0]]--;
      std::memmove(recent, recent + 1, nrecent - 1);
      nrecent--;
    }
    if (i == 5) {
      sevens[p]++;
      streak = streak_who == p ? streak + 1 : 1;
      streak_who = (int8_t)p;
    }
  }
};

struct Hand {
  int8_t res[RES], dev[DEVS], dev_new[DEVS], played[DEVS];
  int8_t settles_left, cities_left, roads_left, road_len, ratio[RES], settles, cities, traded[RES];
};

struct Game {
  int8_t tile_res[TILES], tile_num[TILES], node_port[NODES], owner[NODES], level[NODES], road[EDGES], robber;
  Hand pl[2];
  int8_t bank[RES], deck[25], deck_n;
  int8_t phase, cur, decision, setup_step, last_settle, dev_played, free_roads, ret_phase, discard_left[2];
  int8_t lr, la, winner, truncated, last_roll, balanced;
  int16_t turn;
  int32_t nactions, ndecisions[2];
  Dice dice;
  uint64_t rng;
  Rules rules;
};

// The flat int32 state: field order and sizes are an interface (see STATE_LAYOUT).
const char* STATE_LAYOUT =
    "tile_res:19,tile_num:19,node_port:54,node_owner:54,node_level:54,edge_owner:72,robber:1,"
    "p0_res:5,p0_dev:5,p0_dev_new:5,p0_played:5,p0_settlements_left:1,p0_cities_left:1,p0_roads_left:1,"
    "p0_road_len:1,p0_ratio:5,p0_n_settle:1,p0_n_city:1,p0_traded_for:5,"
    "p1_res:5,p1_dev:5,p1_dev_new:5,p1_played:5,p1_settlements_left:1,p1_cities_left:1,p1_roads_left:1,"
    "p1_road_len:1,p1_ratio:5,p1_n_settle:1,p1_n_city:1,p1_traded_for:5,"
    "bank:5,deck:25,deck_n:1,phase:1,cur:1,decision:1,setup_step:1,last_settle:1,dev_played:1,"
    "free_roads:1,ret_phase:1,discard_left:2,lr_holder:1,la_holder:1,winner:1,truncated:1,last_roll:1,"
    "balanced:1,turn:1,nactions:1,"
    "dice_pairs_left:11,dice_cards_left:1,dice_recent:6,dice_nrecent:1,dice_recent_count:11,"
    "dice_streak_player:1,dice_streak_count:1,dice_sevens:2,dice_rolled:2";

template <class F> void fields(Game& g, F&& f) {
  f(g.tile_res, TILES), f(g.tile_num, TILES), f(g.node_port, NODES), f(g.owner, NODES), f(g.level, NODES);
  f(g.road, EDGES), f(&g.robber, 1);
  for (Hand& h : g.pl) {
    f(h.res, RES), f(h.dev, DEVS), f(h.dev_new, DEVS), f(h.played, DEVS), f(&h.settles_left, 1);
    f(&h.cities_left, 1), f(&h.roads_left, 1), f(&h.road_len, 1), f(h.ratio, RES), f(&h.settles, 1);
    f(&h.cities, 1), f(h.traded, RES);
  }
  f(g.bank, RES), f(g.deck, 25), f(&g.deck_n, 1), f(&g.phase, 1), f(&g.cur, 1), f(&g.decision, 1);
  f(&g.setup_step, 1), f(&g.last_settle, 1), f(&g.dev_played, 1), f(&g.free_roads, 1), f(&g.ret_phase, 1);
  f(g.discard_left, 2), f(&g.lr, 1), f(&g.la, 1), f(&g.winner, 1), f(&g.truncated, 1), f(&g.last_roll, 1);
  f(&g.balanced, 1), f(&g.turn, 1), f(&g.nactions, 1);
  Dice& d = g.dice;
  f(d.left, 11), f(&d.cards, 1), f(d.recent, DICE_MEMORY + 1), f(&d.nrecent, 1), f(d.recent_n, 11);
  f(&d.streak_who, 1), f(&d.streak, 1), f(d.sevens, 2), f(d.rolled, 2);
}
void save(Game& g, int32_t* out) {
  fields(g, [&](auto* a, int n) { for (int i = 0; i < n; i++) *out++ = (int32_t)a[i]; });
}
void load(Game& g, const int32_t* in) {
  fields(g, [&](auto* a, int n) { for (int i = 0; i < n; i++) a[i] = (std::remove_pointer_t<decltype(a)>)*in++; });
}
int state_size() {
  Game g{};
  int n = 0;
  fields(g, [&](auto*, int k) { n += k; });
  return n;
}

// ---------------------------------------------------------------------------------------------------------------
// rules
inline int cards(const Hand& h) {
  int n = 0;
  for (int r = 0; r < RES; r++) n += h.res[r];
  return n;
}
inline int hidden_devs(const Hand& h) {
  int n = 0;
  for (int i = 0; i < DEVS; i++) n += h.dev[i] + h.dev_new[i];
  return n;
}
inline int public_vp(const Game& g, int p) {
  const auto& me = g.pl[p];
  int vp = me.settles + 2 * me.cities;
  if (g.lr == p) vp += 2;
  if (g.la == p) vp += 2;
  return vp;
}
inline int total_vp(const Game& g, int p) { return public_vp(g, p) + g.pl[p].dev[VP] + g.pl[p].dev_new[VP]; }
inline bool sheltered(const Game& g, int p) {  // friendly robber
  return g.rules.friendly_robber && public_vp(g, p) < g.rules.friendly_min_vp;
}
inline bool affords(const Hand& h, const int8_t* cost) {
  for (int r = 0; r < RES; r++)
    if (h.res[r] < cost[r]) return false;
  return true;
}
inline void pay(Game& g, int p, const int8_t* cost) {
  auto& hand = g.pl[p].res;
  for (int r = 0; r < RES; r++) {
    hand[r] -= cost[r];
    g.bank[r] += cost[r];
  }
}
inline bool spot_free(const Game& g, int n) {
  const Graph& B = G();
  if (g.owner[n] >= 0) return false;
  for (int i = 0; i < B.node_deg[n]; i++)
    if (g.owner[B.node_adj[n][i]] >= 0) return false;
  return true;
}
inline bool has_road_at(const Game& g, int n, int p) {
  const Graph& B = G();
  for (int i = 0; i < B.node_deg[n]; i++)
    if (g.road[B.node_edge[n][i]] == p) return true;
  return false;
}
inline bool can_road(const Game& g, int e, int p) {
  const Graph& B = G();
  if (g.road[e] >= 0) return false;
  for (int j = 0; j < 2; j++) {
    const int n = B.edge_node[e][j];
    if (g.owner[n] == p) return true;
    if (g.owner[n] >= 0) continue;
    for (int i = 0; i < B.node_deg[n]; i++)
      if (B.node_edge[n][i] != e && g.road[B.node_edge[n][i]] == p) return true;
  }
  return false;
}
inline bool any_road(const Game& g, int p) {
  for (int e = 0; e < EDGES; e++)
    if (can_road(g, e, p)) return true;
  return false;
}
inline bool on_tile(const Game& g, int t, int p) {
  for (int k = 0; k < 6; k++)
    if (g.owner[G().tile_node[t][k]] == p) return true;
  return false;
}

// longest trail of p's roads from node u (a trail may not pass through an opponent's building)
int trail(const int8_t* owner, const int8_t* road, int p, int u, bool* used) {
  const Graph& B = G();
  int best = 0;
  for (int i = 0; i < B.node_deg[u]; i++) {
    const int e = B.node_edge[u][i], v = B.node_adj[u][i];
    if (road[e] != p || used[e]) continue;
    used[e] = true;
    const int len = 1 + (owner[v] < 0 || owner[v] == p ? trail(owner, road, p, v, used) : 0);
    used[e] = false;
    best = std::max(best, len);
  }
  return best;
}
int longest(const int8_t* owner, const int8_t* road, int p) {
  bool used[EDGES] = {};
  int best = 0;
  for (int n = 0; n < NODES; n++) {
    bool touches = false;
    for (int i = 0; i < G().node_deg[n]; i++) touches |= road[G().node_edge[n][i]] == p;
    if (touches) best = std::max(best, trail(owner, road, p, n, used));
  }
  return best;
}
void update_longest(Game& g) {
  for (int p = 0; p < 2; p++) g.pl[p].road_len = (int8_t)longest(g.owner, g.road, p);
  const int a = g.pl[0].road_len, b = g.pl[1].road_len;
  if (g.lr >= 0) {
    const int mine = g.pl[g.lr].road_len, other = g.pl[1 - g.lr].road_len;
    if (mine >= 5 && mine >= other) return;
    g.lr = other >= 5 && other > mine ? (int8_t)(1 - g.lr) : (int8_t)-1;
  } else if (a >= 5 && a > b) {
    g.lr = 0;
  } else if (b >= 5 && b > a) {
    g.lr = 1;
  }
}
void update_army(Game& g, int p) {
  const int k = g.pl[p].played[KNIGHT];
  if (k >= 3 && (g.la < 0 || (g.la != p && k > g.pl[g.la].played[KNIGHT]))) g.la = (int8_t)p;
}

void new_board(Game& g) {
  const Graph& B = G();
  int8_t res[TILES] = {0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, DESERT};
  shuffle(res, TILES, g.rng);
  std::memcpy(g.tile_res, res, TILES);
  int8_t nums[18];
  for (int v = 2, k = 0; v <= 12; v++)  // one 2 and one 12, two of every other number but 7
    for (int c = v == 7 ? 0 : (v == 2 || v == 12) ? 1 : 2; c > 0; c--) nums[k++] = (int8_t)v;
  for (int attempt = 0; attempt < 1000; attempt++) {  // no two red numbers (6, 8) side by side
    shuffle(nums, 18, g.rng);
    for (int t = 0, k = 0; t < TILES; t++) g.tile_num[t] = g.tile_res[t] == DESERT ? 0 : nums[k++];
    bool ok = true;
    for (int t = 0; t < TILES && ok; t++)
      for (int i = 0; i < B.tile_deg[t] && ok; i++)
        ok = pips(g.tile_num[t]) < 5 || pips(g.tile_num[B.tile_adj[t][i]]) < 5;
    if (ok) break;
  }
  int8_t kinds[PORTS] = {0, 1, 2, 3, 4, ANY_PORT, ANY_PORT, ANY_PORT, ANY_PORT};
  shuffle(kinds, PORTS, g.rng);
  const int8_t gap[PORTS] = {3, 3, 4, 3, 3, 4, 3, 3, 4};
  int at = g.rules.port_offset_random ? rnd_below(g.rng, COAST) : 0;
  std::memset(g.node_port, -1, NODES);
  for (int i = 0; i < PORTS; i++, at += gap[i - 1])
    for (int j = 0; j < 2; j++) g.node_port[B.edge_node[B.coast[at % COAST]][j]] = kinds[i];
  for (int t = 0; t < TILES; t++)
    if (g.tile_res[t] == DESERT) g.robber = (int8_t)t;
}
void new_pieces(Game& g) {
  std::memset(g.owner, -1, NODES);
  std::memset(g.level, 0, NODES);
  std::memset(g.road, -1, EDGES);
  for (Hand& h : g.pl) {
    std::memset(&h, 0, sizeof h);
    h.settles_left = 5, h.cities_left = 4, h.roads_left = 15;
    std::fill(h.ratio, h.ratio + RES, (int8_t)4);
  }
  std::fill(g.bank, g.bank + RES, (int8_t)19);
  for (int i = 0, k = 0; i < DEVS; i++)
    for (int j = 0; j < DECK0[i]; j++) g.deck[k++] = (int8_t)i;
  shuffle(g.deck, 25, g.rng);
  g.deck_n = 25;
  g.phase = SETUP_SETTLE, g.cur = g.decision = 0, g.setup_step = 0, g.last_settle = -1;
  g.dev_played = 0, g.free_roads = 0, g.ret_phase = MAIN, g.discard_left[0] = g.discard_left[1] = 0;
  g.lr = g.la = g.winner = -1, g.truncated = 0, g.last_roll = 0, g.turn = 0;
  g.nactions = 0, g.ndecisions[0] = g.ndecisions[1] = 0;
  g.balanced = (int8_t)(g.rules.dice_mode == 2 ? rnd_below(g.rng, 2) : g.rules.dice_mode == 1);
  g.dice.reset();
}
void new_game(Game& g) {
  new_board(g);
  new_pieces(g);
}

void roll_odds(const Game& g, int roller, double* out) {
  if (!g.balanced) {
    for (int i = 0; i < 11; i++) out[i] = WAYS[i] / 36.0;
    return;
  }
  g.dice.weights(roller, out);
  double s = 0;
  for (int i = 0; i < 11; i++) s += out[i];
  for (int i = 0; i < 11; i++) out[i] = s > 0 ? out[i] / s : WAYS[i] / 36.0;
}

thread_local int forced = -1;  // a chance outcome chosen by the search (roll total, card or resource)

int roll(Game& g, int p) {
  if (!g.balanced) {
    const int total = 2 + rnd_below(g.rng, 6) + rnd_below(g.rng, 6);
    return forced >= 0 ? forced : total;
  }
  g.dice.rolled[p] = 1;
  if (g.dice.cards < DICE_RESHUFFLE) std::memcpy(g.dice.left, WAYS, 11), g.dice.cards = 36;
  double w[11], sum = 0;
  g.dice.weights(p, w);
  for (double x : w) sum += x;
  double u = rnd01(g.rng) * sum;
  int pick = -1;
  for (int i = 0; i < 11 && pick < 0; i++) {
    if (w[i] > 0 && u <= w[i]) pick = i;
    u -= w[i];
  }
  for (int i = 10; i >= 0 && pick < 0; i--)
    if (w[i] > 0) pick = i;
  if (forced >= 0) pick = forced - 2;
  g.dice.record(p, pick);
  return pick + 2;
}

void produce(Game& g, int total) {
  const Graph& B = G();
  int owed[2][RES] = {};
  for (int t = 0; t < TILES; t++)
    if (g.tile_num[t] == total && t != g.robber && g.tile_res[t] != DESERT)
      for (int k = 0; k < 6; k++) {
        const int n = B.tile_node[t][k];
        if (g.owner[n] >= 0) owed[g.owner[n]][g.tile_res[t]] += g.level[n];
      }
  for (int r = 0; r < RES; r++) {
    const int all = owed[0][r] + owed[1][r];
    if (all == 0) continue;
    if (all <= g.bank[r]) {
      g.pl[0].res[r] += owed[0][r], g.pl[1].res[r] += owed[1][r], g.bank[r] -= all;
    } else if (!owed[0][r] != !owed[1][r]) {  // the bank runs short: a lone claimant takes what is left
      const int p = owed[0][r] ? 0 : 1, n = std::min<int>(owed[p][r], g.bank[r]);
      g.pl[p].res[r] += n, g.bank[r] -= n;
    }
  }
}

void steal(Game& g, int thief, int victim) {
  Hand& from = g.pl[victim];
  const int total = cards(from);
  if (!total) return;
  int pick = rnd_below(g.rng, total);  // the pick-th card in resource order
  if (forced >= 0) {
    pick = 0;
    for (int r = 0; r < forced; r++) pick += from.res[r];
  }
  int r = 0;
  while (pick >= from.res[r]) pick -= from.res[r++];
  from.res[r]--;
  g.pl[thief].res[r]++;
}

// ---------------------------------------------------------------------------------------------------------------
// legal moves
int mark(uint8_t* m, int a) { return m[a] = 1; }

int dev_moves(const Game& g, uint8_t* m) {
  if (g.dev_played) return 0;
  const Hand& h = g.pl[g.cur];
  const Graph& B = G();
  int n = 0;
  if (h.dev[KNIGHT] > 0) n += mark(m, PLAY_KNIGHT);
  if (h.dev[ROADS] > 0 && h.roads_left > 0 && any_road(g, g.cur)) n += mark(m, PLAY_ROADS);
  if (h.dev[PLENTY] > 0) {
    int k = 0;
    for (int i = 0; i < 15; i++) {
      const int a = B.plenty[i][0], b = B.plenty[i][1];
      if (a == b ? g.bank[a] >= 2 : g.bank[a] >= 1 && g.bank[b] >= 1) k += mark(m, PLAY_PLENTY + i);
    }
    for (int i = 0; i < 15 && !k; i++)  // fewer than two cards left: take one
      if (B.plenty[i][0] == B.plenty[i][1] && g.bank[B.plenty[i][0]] >= 1) k += mark(m, PLAY_PLENTY + i);
    n += k;
  }
  if (h.dev[MONOPOLY] > 0)
    for (int r = 0; r < RES; r++) n += mark(m, PLAY_MONO + r);
  return n;
}

int robber_moves(const Game& g, uint8_t* m) {
  const bool safe[2] = {sheltered(g, 0), sheltered(g, 1)};
  int n = 0;
  for (int t = 0; t < TILES; t++)
    if (t != g.robber && !(safe[0] && on_tile(g, t, 0)) && !(safe[1] && on_tile(g, t, 1))) n += mark(m, ROBBER + t);
  for (int t = 0; t < TILES && !n; t++)
    if (t != g.robber) n += mark(m, ROBBER + t);
  return n;
}

int legal(const Game& g, uint8_t* m) {
  std::memset(m, 0, NUM_ACTIONS);
  const Graph& B = G();
  const int p = g.decision;
  const Hand& h = g.pl[p];
  int n = 0;
  switch (g.phase) {
    case SETUP_SETTLE:
      for (int v = 0; v < NODES; v++)
        if (spot_free(g, v)) n += mark(m, SETTLE + v);
      break;
    case SETUP_ROAD:
      for (int i = 0; i < B.node_deg[g.last_settle]; i++)
        if (g.road[B.node_edge[g.last_settle][i]] < 0) n += mark(m, ROAD + B.node_edge[g.last_settle][i]);
      break;
    case PRE_ROLL:
      n = mark(m, ROLL) + dev_moves(g, m);
      break;
    case MAIN:
      n = mark(m, END);
      if (h.roads_left > 0 && affords(h, ROAD_COST))
        for (int e = 0; e < EDGES; e++)
          if (can_road(g, e, p)) n += mark(m, ROAD + e);
      if (h.settles_left > 0 && affords(h, SETTLE_COST))
        for (int v = 0; v < NODES; v++)
          if (spot_free(g, v) && has_road_at(g, v, p)) n += mark(m, SETTLE + v);
      if (h.cities_left > 0 && affords(h, CITY_COST))
        for (int v = 0; v < NODES; v++)
          if (g.owner[v] == p && g.level[v] == 1) n += mark(m, CITY + v);
      if (g.deck_n > 0 && affords(h, DEV_COST)) n += mark(m, BUYDEV);
      for (int give = 0; give < RES; give++)
        if (h.res[give] >= h.ratio[give] && !h.traded[give])
          for (int get = 0; get < RES; get++)
            if (get != give && g.bank[get] > 0) n += mark(m, TRADE + trade_id(give, get));
      n += dev_moves(g, m);
      break;
    case DISCARDING:
      for (int r = 0; r < RES; r++)
        if (h.res[r] > 0) n += mark(m, DISCARD + r);
      break;
    case MOVE_ROBBER:
      n = robber_moves(g, m);
      break;
    case FREE_ROAD:
      for (int e = 0; e < EDGES; e++)
        if (can_road(g, e, p)) n += mark(m, ROAD + e);
      break;
    default:
      break;
  }
  return n;
}

// ---------------------------------------------------------------------------------------------------------------
// moves
void to_robber(Game& g, int8_t back) {
  g.phase = MOVE_ROBBER, g.decision = g.cur, g.ret_phase = back;
}
void place(Game& g, int p, int v) {
  g.owner[v] = (int8_t)p, g.level[v] = 1;
  Hand& h = g.pl[p];
  h.settles_left--, h.settles++;
  const int port = g.node_port[v];
  if (port == ANY_PORT)
    for (int r = 0; r < RES; r++) h.ratio[r] = std::min<int8_t>(h.ratio[r], 3);
  else if (port >= 0)
    h.ratio[port] = 2;
}
void do_roll(Game& g) {
  const int total = roll(g, g.cur);
  g.last_roll = (int8_t)total;
  if (total != 7) {
    produce(g, total);
    g.phase = MAIN;
    return;
  }
  for (int q = 0; q < 2; q++) {
    const int n = cards(g.pl[q]);
    g.discard_left[q] = (int8_t)(n > g.rules.discard_limit ? n / 2 : 0);
  }
  if (g.discard_left[g.cur] || g.discard_left[1 - g.cur]) {
    g.phase = DISCARDING;
    g.decision = g.discard_left[g.cur] ? g.cur : (int8_t)(1 - g.cur);
  } else {
    to_robber(g, MAIN);
  }
}

void apply(Game& g, int a) {
  const Graph& B = G();
  g.nactions++;
  g.ndecisions[g.decision]++;
  const int p = g.decision;
  Hand& h = g.pl[p];
  if (a < CITY) {
    const int v = a - SETTLE;
    if (g.phase == SETUP_SETTLE) {
      place(g, p, v);
      g.last_settle = (int8_t)v;
      if (g.setup_step >= 2)  // the second settlement collects its tiles
        for (int i = 0; i < B.node_ntile[v]; i++) {
          const int r = g.tile_res[B.node_tile[v][i]];
          if (r != DESERT && g.bank[r] > 0) h.res[r]++, g.bank[r]--;
        }
      g.phase = SETUP_ROAD;
    } else {
      pay(g, p, SETTLE_COST);
      place(g, p, v);
      update_longest(g);
    }
  } else if (a < ROAD) {
    pay(g, p, CITY_COST);
    g.level[a - CITY] = 2;
    h.cities_left--, h.settles_left++, h.settles--, h.cities++;
  } else if (a < ROBBER) {
    g.road[a - ROAD] = (int8_t)p;
    h.roads_left--;
    if (g.phase == SETUP_ROAD) {
      static const int8_t order[4] = {0, 1, 1, 0};
      if (++g.setup_step == 4)
        g.phase = PRE_ROLL, g.cur = g.decision = 0, g.turn = 0;
      else
        g.phase = SETUP_SETTLE, g.cur = g.decision = order[g.setup_step];
      update_longest(g);
    } else if (g.phase == FREE_ROAD) {
      update_longest(g);
      if (--g.free_roads <= 0 || h.roads_left <= 0 || !any_road(g, p)) g.phase = g.ret_phase;
    } else {
      pay(g, p, ROAD_COST);
      update_longest(g);
    }
  } else if (a < BUYDEV) {
    const int t = a - ROBBER, victim = 1 - g.cur;
    g.robber = (int8_t)t;
    if (on_tile(g, t, victim) && !sheltered(g, victim)) steal(g, g.cur, victim);
    g.phase = g.ret_phase, g.decision = g.cur;
  } else if (a == BUYDEV) {
    pay(g, p, DEV_COST);
    h.dev_new[g.deck[--g.deck_n]]++;
  } else if (a < PLAY_KNIGHT) {
    const int give = B.give[a - TRADE], get = B.get[a - TRADE];
    h.res[give] -= h.ratio[give], g.bank[give] += h.ratio[give];
    h.res[get]++, g.bank[get]--;
    h.traded[get] = 1;
  } else if (a < ROLL) {
    const int card = a == PLAY_KNIGHT ? KNIGHT : a == PLAY_ROADS ? ROADS : a < PLAY_MONO ? PLENTY : MONOPOLY;
    h.dev[card]--, h.played[card]++, g.dev_played = 1;
    if (card == KNIGHT) {
      update_army(g, p);
      to_robber(g, g.phase);
    } else if (card == ROADS) {
      g.free_roads = 2, g.ret_phase = g.phase, g.phase = FREE_ROAD;
    } else if (card == PLENTY) {
      for (int j = 0; j < 2; j++) {
        const int r = B.plenty[a - PLAY_PLENTY][j];
        if (g.bank[r] > 0) h.res[r]++, g.bank[r]--;
      }
    } else {
      const int r = a - PLAY_MONO;
      h.res[r] += g.pl[1 - p].res[r], g.pl[1 - p].res[r] = 0;
    }
  } else if (a == ROLL) {
    do_roll(g);
  } else if (a == END) {
    for (int i = 0; i < DEVS; i++) h.dev[i] += h.dev_new[i], h.dev_new[i] = 0;
    std::memset(h.traded, 0, RES);
    g.dev_played = 0, g.cur = g.decision = (int8_t)(1 - g.cur), g.phase = PRE_ROLL, g.turn++;
  } else {
    const int r = a - DISCARD;
    h.res[r]--, g.bank[r]++;
    if (--g.discard_left[p] == 0) {
      if (p == g.cur && g.discard_left[1 - p] > 0)
        g.decision = (int8_t)(1 - p);
      else
        to_robber(g, MAIN);
    }
  }
  if (g.phase != OVER && total_vp(g, g.cur) >= g.rules.vp_to_win) g.winner = g.cur, g.phase = OVER;
  if (g.phase != OVER && g.nactions >= g.rules.max_actions) g.truncated = 1, g.winner = -1, g.phase = OVER;
}

void play_forced(Game& g) {  // make moves that have no alternative (they don't count as decisions)
  uint8_t m[NUM_ACTIONS];
  while (g.phase != OVER && legal(g, m) == 1) {
    const int p = g.decision;
    apply(g, (int)(std::find(m, m + NUM_ACTIONS, 1) - m));
    g.ndecisions[p]--;
  }
}

void write_info(const Game& g, int32_t* o) {
  const int32_t v[INFO] = {g.winner, total_vp(g, 0), total_vp(g, 1), g.turn, g.nactions, g.truncated,
                           g.ndecisions[0], g.ndecisions[1]};
  std::memcpy(o, v, sizeof v);
}
void write_final(const Game& g, int32_t* o) {
  write_info(g, o);
  for (int n = 0; n < NODES; n++) o[INFO + n] = g.owner[n] < 0 ? 0 : 2 * g.owner[n] + g.level[n];
  for (int e = 0; e < EDGES; e++) o[INFO + NODES + e] = g.road[e] + 1;
}

// ---------------------------------------------------------------------------------------------------------------
// observation (layout: FEATURE_LAYOUT; every feature is from `me`'s point of view and public information)
const char* FEATURE_LAYOUT =
    "node="
    "own_me_settle:1,own_me_city:1,own_op_settle:1,own_op_city:1,open:1,road_me:1,road_op:1,port:6,pips:5,"
    "pips_total:1,robber_adj:1,settle_ok_me:1,settle_ok_op:1,dist_me:5,dist_op:5,pips_live:1,land_tiles:1,"
    "res_kinds:1,p_pay_next:1,lr_cut_op:1,lr_cut_me:1;"
    "edge=road_me:1,road_op:1,conn_me:1,conn_op:1,dlr_me:1,dlr_op:1,coastal:1,port_edge:1;"
    "tile=res:6,pips:1,number:10,robber:1,bld_me:1,bld_op:1,prod_me:1,prod_op:1,robber_ok:1,steal_me:1,"
    "steal_op:1,hurts_me:1,p_num_me:1,p_num_op:1;"
    "glob="
    "res_me:5,res_op:5,hand_me:1,hand_op:1,dev_me:5,dev_new_me:5,dev_hidden_op:1,played_me:5,played_op:5,"
    "deck:1,bank:5,vp_me:1,vp_pub_me:1,vp_pub_op:1,lr_me:1,lr_op:1,la_me:1,la_op:1,road_len_me:1,"
    "road_len_op:1,left_me:3,left_op:3,phase:7,dev_played:1,free_roads:1,discard_me:1,my_turn:1,seat0:1,"
    "turn:1,setup_step:4,ratio_me:5,ratio_op:5,balanced:1,dice_pairs:11,dice_recent:11,dice_cards:1,"
    "streak_me:1,streak_op:1,sevens_me:1,sevens_op:1,last_roll:11,prot_me:1,prot_op:1,vp_to_win:1,"
    "roll_me:11,roll_op:11,i_roll_next:1,has_rolled:1,discard_op:1,over_limit_me:1,over_limit_op:1,"
    "traded_me:5,prod_me:5,prod_raw_me:5,prod_op:5,prod_raw_op:5,spot_best_me:3,spot_n_me:3,"
    "spot_best_op:3,spot_n_op:3,need_me:4,need_trade_me:4,eta_me:4,need_op:4,need_trade_op:4,eta_op:4,"
    "opp_dev_exp:5,draw_odds:5,opp_vp_exp:1,opp_win_in1:1,opp_win_in2:1,vp_gain_me:1,vp_gain_op:1,"
    "army_need_me:1,army_need_op:1,road_need_me:1,road_need_op:1;"
    "priv=opp_dev:5,opp_dev_new:5,deck_comp:5,deck_top:5,opp_vp:1";

double choose(int n, int k) {
  static const auto table = [] {
    std::vector<std::vector<double>> c(26, std::vector<double>(26, 0.0));
    for (int i = 0; i < 26; i++) {
      c[i][0] = 1;
      for (int j = 1; j <= i; j++) c[i][j] = c[i - 1][j - 1] + (j < i ? c[i - 1][j] : 0.0);
    }
    return c;
  }();
  return n < 0 || k < 0 || k > n || n > 25 ? 0.0 : table[n][k];
}

// where player p can reach: road distance to each corner, buildable corners, buildable sides and how much each
// side would add to p's longest road
struct Reach {
  int8_t dist[NODES];
  uint8_t ok[NODES], conn[EDGES];
  int8_t gain[EDGES];
};
void reach(const Game& g, int p, bool setup, Reach& R) {
  const Graph& B = G();
  const int q = 1 - p;
  std::memset(R.dist, 99, NODES);
  int8_t queue[NODES];
  int head = 0, tail = 0;
  for (int n = 0; n < NODES; n++)
    if (g.owner[n] != q && (g.owner[n] == p || has_road_at(g, n, p))) R.dist[n] = 0, queue[tail++] = (int8_t)n;
  while (head < tail) {
    const int u = queue[head++];
    for (int i = 0; i < B.node_deg[u]; i++) {
      const int v = B.node_adj[u][i];
      if (g.road[B.node_edge[u][i]] < 0 && g.owner[v] != q && R.dist[v] > R.dist[u] + 1)
        R.dist[v] = (int8_t)(R.dist[u] + 1), queue[tail++] = (int8_t)v;
    }
  }
  for (int n = 0; n < NODES; n++) R.ok[n] = spot_free(g, n) && (setup || R.dist[n] == 0);
  int8_t part[NODES];  // connected pieces of p's road network
  std::memset(part, -1, NODES);
  for (int s = 0, np = 0; s < NODES; s++) {
    if (part[s] >= 0 || g.owner[s] == q || !has_road_at(g, s, p)) continue;
    int8_t stack[NODES];
    int top = 0;
    stack[top++] = (int8_t)s, part[s] = (int8_t)np;
    while (top) {
      const int u = stack[--top];
      for (int i = 0; i < B.node_deg[u]; i++) {
        const int v = B.node_adj[u][i];
        if (g.road[B.node_edge[u][i]] == p && g.owner[v] != q && part[v] < 0) part[v] = (int8_t)np, stack[top++] = (int8_t)v;
      }
    }
    np++;
  }
  int8_t arm[NODES];  // longest trail starting at a corner
  std::memset(arm, -1, NODES);
  auto arm_len = [&](int x) -> int {
    if (g.owner[x] == q) return 0;
    if (arm[x] < 0) {
      bool used[EDGES] = {};
      arm[x] = (int8_t)trail(g.owner, g.road, p, x, used);
    }
    return arm[x];
  };
  const int now = g.pl[p].road_len;
  for (int e = 0; e < EDGES; e++) {
    R.conn[e] = can_road(g, e, p);
    R.gain[e] = 0;
    if (!R.conn[e]) continue;
    const int a = B.edge_node[e][0], b = B.edge_node[e][1];
    int len;
    if (part[a] >= 0 && part[a] == part[b]) {  // closes a loop: recount
      int8_t road[EDGES];
      std::memcpy(road, g.road, EDGES);
      road[e] = (int8_t)p;
      len = longest(g.owner, road, p);
    } else {
      len = std::max(now, 1 + arm_len(a) + arm_len(b));
    }
    R.gain[e] = (int8_t)(len - now);
  }
}

int road_cut(const Game& g, int p, int n) {  // how much a settlement of p's at n would shorten q's longest road
  const Graph& B = G();
  const int q = 1 - p;
  int theirs = 0;
  for (int i = 0; i < B.node_deg[n]; i++) theirs += g.road[B.node_edge[n][i]] == q;
  if (theirs < 2) return 0;
  int8_t owner[NODES];
  std::memcpy(owner, g.owner, NODES);
  owner[n] = (int8_t)p;
  return g.pl[q].road_len - longest(owner, g.road, q);
}

// what `me` can infer about the opponent's hidden dev cards from the unseen cards alone
struct DevGuess {
  double held[DEVS], draw[DEVS], vp, within1, within2, knight;
};
DevGuess guess_devs(const Game& g, int me) {
  const int op = 1 - me;
  const Hand &M = g.pl[me], &O = g.pl[op];
  int unseen[DEVS], total = 0;
  for (int i = 0; i < DEVS; i++) total += unseen[i] = DECK0[i] - M.dev[i] - M.dev_new[i] - M.played[i] - O.played[i];
  const int h = hidden_devs(O), V = unseen[VP], NV = total - V, K = unseen[KNIGHT];
  const int pub = public_vp(g, op), cap = g.rules.vp_to_win - 1 - pub;
  const int lo = std::max(0, h - NV), hi = std::min(h, V);
  double w[DEVS + 2] = {}, sum = 0;
  for (int pass = 0; pass < 2 && sum <= 0; pass++)  // a hand that would already have won is ruled out if possible
    for (int x = lo; x <= hi; x++) sum += w[x] = pass == 0 && x > cap ? 0.0 : choose(V, x) * choose(NV, h - x);
  DevGuess d{};
  if (sum <= 0) return d;
  double ev = 0, none = 0;
  for (int x = lo; x <= hi; x++) {
    const double px = w[x] / sum, c = choose(NV, h - x);
    ev += x * px;
    d.within1 += pub + x >= g.rules.vp_to_win - 1 ? px : 0;
    d.within2 += pub + x >= g.rules.vp_to_win - 2 ? px : 0;
    none += px * (c > 0 ? choose(NV - K, h - x) / c : 1.0);
  }
  for (int i = 0; i < DEVS; i++) d.held[i] = i == VP ? ev : NV > 0 ? (h - ev) * unseen[i] / NV : 0.0;
  const int deck = total - h;
  for (int i = 0; i < DEVS; i++) d.draw[i] = deck > 0 ? std::max(0.0, unseen[i] - d.held[i]) / deck : 0.0;
  d.vp = pub + ev;
  d.knight = 1.0 - none;
  return d;
}

int short_of(const int8_t* res, const int8_t* cost) {
  int n = 0;
  for (int r = 0; r < RES; r++) n += std::max(0, cost[r] - res[r]);
  return n;
}
int short_after_trades(const Hand& h, const int8_t* cost) {
  int miss = 0, trades = 0;
  for (int r = 0; r < RES; r++) {
    if (h.res[r] < cost[r])
      miss += cost[r] - h.res[r];
    else if (!h.traded[r])
      trades += (h.res[r] - cost[r]) / h.ratio[r];
  }
  return std::max(0, miss - trades);
}
int rolls_until(const Hand& h, const int8_t* cost, const double* rate) {
  if (short_after_trades(h, cost) == 0) return 0;
  for (int t = 1; t < 20; t++) {
    double miss = 0, trades = 0;
    for (int r = 0; r < RES; r++) {
      const double x = h.res[r] + t * rate[r];
      if (x < cost[r])
        miss += cost[r] - x;
      else
        trades += (x - cost[r]) / h.ratio[r];
    }
    if (miss <= trades + 1e-9) return t;
  }
  return 20;
}

// VP p could add this turn from the cards in hand (settlements in reach, cities, longest road), plus 2 x the
// chance of taking largest army with a knight
float vp_now(const Game& g, int p, const Reach& R, double knight) {
  if (g.phase <= SETUP_ROAD || g.phase == OVER) return 0;
  const Graph& B = G();
  const Hand& h = g.pl[p];
  const int q = 1 - p;
  int near[NODES], nn = 0;
  bool one_road = false;
  for (int n = 0; n < NODES; n++) {
    if (!spot_free(g, n)) continue;
    if (R.dist[n] == 0) near[nn++] = n;
    else if (R.dist[n] == 1) one_road = true;
  }
  int two = std::min(nn, 1);
  for (int i = 0; i < nn && two < 2; i++)
    for (int j = i + 1; j < nn && two < 2; j++) {
      bool adj = false;
      for (int k = 0; k < B.node_deg[near[i]]; k++) adj |= B.node_adj[near[i]][k] == near[j];
      if (!adj) two = 2;
    }
  bool road_vp = false;
  for (int e = 0; e < EDGES && g.lr != p && !road_vp; e++)
    road_vp = R.conn[e] && h.road_len + R.gain[e] >= 5 && h.road_len + R.gain[e] > g.pl[q].road_len;
  int best = 0;
  for (int lr = 0; lr <= (int)road_vp; lr++)
    for (int s1 = 0; s1 <= (int)one_road; s1++)
      for (int s0 = 0; s0 <= two; s0++)
        for (int c = 0; c <= 4; c++) {
          const int s = s0 + s1, roads = s1 + lr;
          if (s > h.settles_left || roads > h.roads_left || c > h.cities_left || c > h.settles + s) continue;
          int8_t cost[RES];
          for (int r = 0; r < RES; r++)
            cost[r] = (int8_t)(c * CITY_COST[r] + s * SETTLE_COST[r] + roads * ROAD_COST[r]);
          if (short_after_trades(h, cost) == 0) best = std::max(best, c + s + 2 * lr);
        }
  const int k = h.played[KNIGHT] + 1;
  const bool army = g.la != p && k >= 3 && (g.la < 0 || k > g.pl[g.la].played[KNIGHT]);
  return (float)(best + (army ? 2.0 * knight : 0.0));
}

void observe(const Game& g, int me, float* o) {
  const Graph& B = G();
  std::memset(o, 0, OBS * sizeof(float));
  const int op = 1 - me;
  const Hand &M = g.pl[me], &O = g.pl[op];
  float* node = o;
  float* edge = node + NODES * NODE_F;
  float* tile = edge + EDGES * EDGE_F;
  float* f = tile + TILES * TILE_F;
  const bool setup = g.phase <= SETUP_ROAD;
  Reach R[2];
  reach(g, me, setup, R[0]);
  reach(g, op, setup, R[1]);
  const bool before_roll =
      g.phase == PRE_ROLL || ((g.phase == MOVE_ROBBER || g.phase == FREE_ROAD) && g.ret_phase == PRE_ROLL);
  const int roller = before_roll ? g.cur : setup ? 0 : 1 - g.cur;
  double odds[2][11];
  roll_odds(g, me, odds[0]);
  roll_odds(g, op, odds[1]);
  const double* next = odds[roller == me ? 0 : 1];
  const bool safe_me = sheltered(g, me), safe_op = sheltered(g, op);
  uint8_t legal_robber[NUM_ACTIONS] = {};
  robber_moves(g, legal_robber);

  double prod[2][RES] = {}, prod_all[2][RES] = {};
  for (int t = 0; t < TILES; t++) {
    float* x = tile + t * TILE_F;
    const int res = g.tile_res[t], num = g.tile_num[t];
    const bool land = res != DESERT;
    int lv[2] = {0, 0};
    for (int k = 0; k < 6; k++) {
      const int n = B.tile_node[t][k];
      if (g.owner[n] == me) lv[0] += g.level[n];
      if (g.owner[n] == op) lv[1] += g.level[n];
    }
    const int pip = land ? pips(num) : 0;
    x[res] = 1;
    if (land) x[6] = pip / 5.0f, x[7 + number_slot(num)] = 1;
    x[17] = t == g.robber;
    x[18] = lv[0] / 4.0f, x[19] = lv[1] / 4.0f;
    x[20] = pip * lv[0] / 10.0f, x[21] = pip * lv[1] / 10.0f;
    x[22] = legal_robber[ROBBER + t];
    x[23] = lv[1] > 0 && !safe_op && cards(O) > 0;
    x[24] = lv[0] > 0 && !safe_me && cards(M) > 0;
    x[25] = land && lv[0] > 0;
    if (!land) continue;
    x[26] = (float)odds[0][num - 2], x[27] = (float)odds[1][num - 2];
    for (int s = 0; s < 2; s++) {
      prod_all[s][res] += pip * lv[s];
      if (t != g.robber) prod[s][res] += pip * lv[s];
    }
  }

  int spot_pips[NODES];
  for (int n = 0; n < NODES; n++) {
    float* x = node + n * NODE_F;
    const int who = g.owner[n];
    if (who >= 0) x[(who == me ? 0 : 2) + (g.level[n] == 2)] = 1;
    x[4] = spot_free(g, n), x[5] = has_road_at(g, n, me), x[6] = has_road_at(g, n, op);
    if (g.node_port[n] >= 0) x[7 + g.node_port[n]] = 1;
    int all = 0, live = 0, kinds = 0, seen_res = 0, seen_num = 0;
    double pay = 0;
    for (int i = 0; i < B.node_ntile[n]; i++) {
      const int t = B.node_tile[n][i], res = g.tile_res[t];
      if (t == g.robber) x[19] = 1;
      if (res == DESERT) continue;
      const int num = g.tile_num[t], pip = pips(num);
      x[13 + res] += pip / 10.0f;
      all += pip;
      if (!(seen_res >> res & 1)) seen_res |= 1 << res, kinds++;
      if (t == g.robber) continue;
      live += pip;
      if (!(seen_num >> num & 1)) seen_num |= 1 << num, pay += next[num - 2];
    }
    spot_pips[n] = all;
    x[18] = all / 15.0f;
    x[20] = R[0].ok[n], x[21] = R[1].ok[n];
    x[22 + std::min<int>(R[0].dist[n], 4)] = 1;
    x[27 + std::min<int>(R[1].dist[n], 4)] = 1;
    x[32] = live / 15.0f, x[33] = B.node_ntile[n] / 3.0f, x[34] = kinds / 3.0f, x[35] = (float)pay;
    if (R[0].ok[n]) x[36] = road_cut(g, me, n) / 5.0f;
    if (R[1].ok[n]) x[37] = road_cut(g, op, n) / 5.0f;
  }

  for (int e = 0; e < EDGES; e++) {
    float* x = edge + e * EDGE_F;
    const bool rim = B.edge_ntile[e] == 1;
    x[0] = g.road[e] == me, x[1] = g.road[e] == op, x[2] = R[0].conn[e], x[3] = R[1].conn[e];
    x[4] = R[0].gain[e] / 5.0f, x[5] = R[1].gain[e] / 5.0f, x[6] = rim;
    x[7] = rim && g.node_port[B.edge_node[e][0]] >= 0 && g.node_port[B.edge_node[e][1]] >= 0;
  }

  int k = 0;
  auto put = [&](double v) { f[k++] = (float)v; };
  for (int r = 0; r < RES; r++) put(M.res[r] / 10.0f);
  for (int r = 0; r < RES; r++) put(O.res[r] / 10.0f);
  put(cards(M) / 20.0f), put(cards(O) / 20.0f);
  for (int i = 0; i < DEVS; i++) put(M.dev[i] / 5.0f);
  for (int i = 0; i < DEVS; i++) put(M.dev_new[i] / 5.0f);
  put(hidden_devs(O) / 5.0f);
  for (int i = 0; i < DEVS; i++) put(M.played[i] / 5.0f);
  for (int i = 0; i < DEVS; i++) put(O.played[i] / 5.0f);
  put(g.deck_n / 25.0f);
  for (int r = 0; r < RES; r++) put(g.bank[r] / 19.0f);
  put(total_vp(g, me) / 15.0f), put(public_vp(g, me) / 15.0f), put(public_vp(g, op) / 15.0f);
  put(g.lr == me), put(g.lr == op), put(g.la == me), put(g.la == op);
  put(M.road_len / 15.0f), put(O.road_len / 15.0f);
  for (const Hand* h : {&M, &O}) put(h->settles_left / 5.0f), put(h->cities_left / 4.0f), put(h->roads_left / 15.0f);
  if (g.phase < OVER) f[k + g.phase] = 1;
  k += 7;
  put(g.dev_played), put(g.free_roads / 2.0f), put(g.discard_left[me] / 10.0f), put(g.cur == me), put(me == 0);
  put(g.turn / 100.0f);
  if (setup && g.setup_step < 4) f[k + g.setup_step] = 1;
  k += 4;
  for (const Hand* h : {&M, &O})
    for (int r = 0; r < RES; r++) put((4 - h->ratio[r]) / 2.0f);
  const Dice& d = g.dice;
  put(g.balanced);
  for (int i = 0; i < 11; i++) put(g.balanced ? d.left[i] / 6.0f : 0);
  for (int i = 0; i < 11; i++) put(g.balanced ? d.recent_n[i] / 3.0f : 0);
  put(g.balanced ? d.cards / 36.0f : 0);
  put(g.balanced && d.streak_who == me ? d.streak / 3.0f : 0);
  put(g.balanced && d.streak_who == op ? d.streak / 3.0f : 0);
  put(d.sevens[me] / 5.0f), put(d.sevens[op] / 5.0f);
  if (g.last_roll >= 2) f[k + g.last_roll - 2] = 1;
  k += 11;
  put(safe_me), put(safe_op), put((g.rules.vp_to_win - total_vp(g, me)) / 15.0f);
  for (int s = 0; s < 2; s++)
    for (int i = 0; i < 11; i++) put(odds[s][i]);
  put(roller == me), put(!setup && !before_roll && g.phase != OVER), put(g.discard_left[op] / 10.0f);
  put(cards(M) > g.rules.discard_limit), put(cards(O) > g.rules.discard_limit);
  for (int r = 0; r < RES; r++) put(M.traded[r]);
  for (int s = 0; s < 2; s++) {
    for (int r = 0; r < RES; r++) put(prod[s][r] / 20.0);
    for (int r = 0; r < RES; r++) put(prod_all[s][r] / 20.0);
  }
  for (int s = 0; s < 2; s++) {
    float best[3] = {0, 0, 0};
    int count[3] = {0, 0, 0};
    for (int n = 0; n < NODES; n++)
      if (spot_free(g, n))
        for (int j = setup ? 0 : R[s].dist[n]; j < 3; j++) best[j] = std::max(best[j], spot_pips[n] / 15.0f), count[j]++;
    for (int j = 0; j < 3; j++) put(best[j]);
    for (int j = 0; j < 3; j++) put(std::min(count[j], 10) / 10.0f);
  }
  for (int s = 0; s < 2; s++) {
    const Hand& h = s == 0 ? M : O;
    double rate[RES];
    for (int r = 0; r < RES; r++) rate[r] = prod[s][r] / 36.0;
    for (int b = 0; b < 4; b++) put(short_of(h.res, COSTS[b]) / (float)COST_SIZE[b]);
    for (int b = 0; b < 4; b++) put(short_after_trades(h, COSTS[b]) / (float)COST_SIZE[b]);
    for (int b = 0; b < 4; b++) put(rolls_until(h, COSTS[b], rate) / 20.0f);
  }
  const DevGuess dg = guess_devs(g, me);
  for (int i = 0; i < DEVS; i++) put(dg.held[i] / 5.0);
  for (int i = 0; i < DEVS; i++) put(dg.draw[i]);
  put(dg.vp / 15.0), put(dg.within1), put(dg.within2);
  const double knight_me = g.cur == me ? (M.dev[KNIGHT] > 0 && !g.dev_played) : (M.dev[KNIGHT] + M.dev_new[KNIGHT] > 0);
  const double knight_op = g.cur == op && g.dev_played ? 0.0 : dg.knight;
  put(vp_now(g, me, R[0], knight_me) / 5.0f), put(vp_now(g, op, R[1], knight_op) / 5.0f);
  for (int p : {me, op}) {
    const int need = g.la == p ? 0 : std::max(3, g.la >= 0 ? g.pl[g.la].played[KNIGHT] + 1 : 3) - g.pl[p].played[KNIGHT];
    put(std::min(std::max(need, 0), 5) / 5.0f);
  }
  for (int p : {me, op}) {
    const int need = g.lr == p ? 0 : std::max(5, g.pl[1 - p].road_len + 1) - g.pl[p].road_len;
    put(std::min(std::max(need, 0), 10) / 10.0f);
  }
}

void observe_hidden(const Game& g, int me, float* o) {  // what `me` can't see (training targets only)
  std::memset(o, 0, PRIV_F * sizeof(float));
  const Hand& O = g.pl[1 - me];
  int left[DEVS] = {};
  for (int j = 0; j < g.deck_n; j++) left[g.deck[j]]++;
  for (int i = 0; i < DEVS; i++) o[i] = O.dev[i] / 5.0f, o[5 + i] = O.dev_new[i] / 5.0f, o[10 + i] = left[i] / 5.0f;
  if (g.deck_n > 0) o[15 + g.deck[g.deck_n - 1]] = 1;
  o[20] = total_vp(g, 1 - me) / 15.0f;
}

// ---------------------------------------------------------------------------------------------------------------
// hidden information: deal the opponent's unseen dev cards (and the deck) consistently with what `me` knows
struct Unseen {
  int pool[DEVS], held_old, held_new;
};
Unseen unseen_by(const Game& g, int me) {
  const Hand &M = g.pl[me], &O = g.pl[1 - me];
  Unseen u{};
  for (int i = 0; i < DEVS; i++) {
    u.pool[i] = DECK0[i] - M.dev[i] - M.dev_new[i] - M.played[i] - O.played[i];
    u.held_old += O.dev[i], u.held_new += O.dev_new[i];
  }
  return u;
}
void deal(Game& g, int me, const Unseen& u, const int8_t* hand_cards, int nh, const int8_t* deck, int nd) {
  Hand& O = g.pl[1 - me];
  std::memset(O.dev, 0, DEVS);
  std::memset(O.dev_new, 0, DEVS);
  for (int k = 0; k < nh; k++) (k < u.held_old ? O.dev : O.dev_new)[hand_cards[k]]++;
  g.deck_n = (int8_t)nd;
  std::memcpy(g.deck, deck, nd);
}

void deal_uniform(Game& g, int me, uint64_t& rng) {
  const Unseen u = unseen_by(g, me);
  int8_t c[25];
  int n = 0;
  for (int i = 0; i < DEVS; i++)
    for (int k = 0; k < u.pool[i]; k++) c[n++] = (int8_t)i;
  const int h = u.held_old + u.held_new, pub = public_vp(g, 1 - me);
  for (int attempt = 0; attempt < 64; attempt++) {  // not a hand that would already have won
    shuffle(c, n, rng);
    int vp = 0;
    for (int k = 0; k < h; k++) vp += c[k] == VP;
    if (pub + vp < g.rules.vp_to_win) break;
  }
  deal(g, me, u, c, h, c + h, n - h);
}

int pick(const double* w, int n, uint64_t& rng) {  // index drawn in proportion to w (negatives count as 0)
  double sum = 0;
  for (int i = 0; i < n; i++) sum += std::max(0.0, w[i]);
  if (!(sum > 0)) return -1;
  double u = rnd01(rng) * sum;
  int i = 0;
  for (; i < n - 1; i++)
    if ((u -= std::max(0.0, w[i])) < 0) break;
  return i;
}

void deal_vp(Game& g, int me, uint64_t& rng, const double* prob, int n) {  // prob[x]: x of the hidden cards are VPs
  const Unseen u = unseen_by(g, me);
  const int h = u.held_old + u.held_new;
  int8_t other[25];
  int no = 0;
  for (int i = 0; i < DEVS; i++)
    for (int k = 0; i != VP && k < u.pool[i]; k++) other[no++] = (int8_t)i;
  const int lo = std::max(0, h - no);
  const int hi = std::min({h, u.pool[VP], n - 1, g.rules.vp_to_win - 1 - public_vp(g, 1 - me)});
  const int x = h == 0 || hi < lo ? -1 : pick(prob + lo, hi - lo + 1, rng);
  if (x < 0) return deal_uniform(g, me, rng);
  const int vps = lo + x;
  shuffle(other, no, rng);
  int8_t hand[25], deck[25];
  int nd = 0;
  for (int k = 0; k < h; k++) hand[k] = k < vps ? (int8_t)VP : other[k - vps];
  for (int k = h - vps; k < no; k++) deck[nd++] = other[k];
  for (int k = 0; k < u.pool[VP] - vps; k++) deck[nd++] = (int8_t)VP;
  shuffle(deck, nd, rng);
  deal(g, me, u, hand, h, deck, nd);
}

void deal_hand(Game& g, int me, uint64_t& rng, const int8_t* hands, const double* prob, int n) {
  const Unseen u = unseen_by(g, me);
  const int k = pick(prob, n, rng);
  const int8_t* h = k >= 0 ? hands + DEVS * k : nullptr;
  int size = 0;
  for (int i = 0; h && i < DEVS; i++) {
    if (h[i] < 0 || h[i] > u.pool[i]) h = nullptr;
    else size += h[i];
  }
  if (!h || size != u.held_old + u.held_new) return deal_uniform(g, me, rng);
  int8_t hand[25], deck[25];
  int nh = 0, nd = 0;
  for (int i = 0; i < DEVS; i++)
    for (int j = 0; j < u.pool[i]; j++) (j < h[i] ? hand[nh++] : deck[nd++]) = (int8_t)i;
  shuffle(hand, nh, rng);
  shuffle(deck, nd, rng);
  deal(g, me, u, hand, nh, deck, nd);
}

// ---------------------------------------------------------------------------------------------------------------
// chance: the outcomes of a roll, a dev-card draw or a steal, so the search can branch on them
constexpr int MAX_OUT = 11;
int chance_kind(const Game& g, int a) {
  if (a == ROLL) return g.phase == PRE_ROLL ? 1 : 0;
  if (a == BUYDEV) return g.phase == MAIN && g.deck_n > 0 ? 2 : 0;
  if (a >= ROBBER && a < BUYDEV && g.phase == MOVE_ROBBER) {
    const int v = 1 - g.cur;
    return on_tile(g, a - ROBBER, v) && !sheltered(g, v) && cards(g.pl[v]) > 0 ? 3 : 0;
  }
  return 0;
}
int outcomes(const Game& g, int a, int8_t* code, double* prob) {
  int n = 0;
  const int kind = chance_kind(g, a);
  if (kind == 1) {
    double d[11];
    roll_odds(g, g.cur, d);
    for (int i = 0; i < 11; i++)
      if (d[i] > 0) code[n] = (int8_t)(i + 2), prob[n++] = d[i];
  } else if (kind == 2) {
    int left[DEVS] = {};
    for (int j = 0; j < g.deck_n; j++) left[g.deck[j]]++;
    for (int c = 0; c < DEVS; c++)
      if (left[c]) code[n] = (int8_t)c, prob[n++] = (double)left[c] / g.deck_n;
  } else if (kind == 3) {
    const Hand& v = g.pl[1 - g.cur];
    for (int r = 0; r < RES; r++)
      if (v.res[r]) code[n] = (int8_t)r, prob[n++] = (double)v.res[r] / cards(v);
  }
  return n;
}
void apply_outcome(Game& g, int a, int outcome) {
  const int kind = chance_kind(g, a);
  if (kind == 2) {  // put the drawn card on top
    for (int j = g.deck_n - 1; j >= 0; j--)
      if (g.deck[j] == outcome) {
        std::swap(g.deck[j], g.deck[g.deck_n - 1]);
        break;
      }
  }
  if (kind == 1 || kind == 3) forced = outcome;
  apply(g, a);
  forced = -1;
}

// ---------------------------------------------------------------------------------------------------------------
// worker threads for batches of games / searches
class Workers {
 public:
  explicit Workers(int n) {
    for (int i = 0; i < n; i++) threads_.emplace_back([this] { run(); });
  }
  ~Workers() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      quit_ = true;
    }
    wake_.notify_all();
    for (auto& t : threads_) t.join();
  }
  void each(int n, const std::function<void(int)>& fn) {
    if (n <= 1 || threads_.empty()) {
      for (int i = 0; i < n; i++) fn(i);
      return;
    }
    std::unique_lock<std::mutex> lk(mu_);
    job_ = &fn, items_ = n, next_ = 0, busy_ = (int)threads_.size(), round_++;
    wake_.notify_all();
    done_.wait(lk, [&] { return busy_ == 0; });
  }

 private:
  void run() {
    uint64_t seen = 0;
    for (;;) {
      const std::function<void(int)>* job;
      int n;
      {
        std::unique_lock<std::mutex> lk(mu_);
        wake_.wait(lk, [&] { return quit_ || round_ != seen; });
        if (quit_) return;
        seen = round_, job = job_, n = items_;
      }
      for (int i; (i = next_.fetch_add(1)) < n;) (*job)(i);
      std::lock_guard<std::mutex> lk(mu_);
      if (--busy_ == 0) done_.notify_one();
    }
  }
  std::vector<std::thread> threads_;
  std::mutex mu_;
  std::condition_variable wake_, done_;
  const std::function<void(int)>* job_ = nullptr;
  std::atomic<int> next_{0};
  int items_ = 0, busy_ = 0;
  uint64_t round_ = 0;
  bool quit_ = false;
};

// ---------------------------------------------------------------------------------------------------------------
// many games stepped together (self-play, matches)
struct Batch {
  std::vector<Game> games;
  Workers* workers = nullptr;
  int nvp = 0;
  double vp_prob[26];
  ~Batch() { delete workers; }
  void each(int n, int chunk, const std::function<void(int)>& fn) {
    const int parts = (n + chunk - 1) / chunk;
    auto part = [&](int c) {
      for (int i = c * chunk; i < std::min(n, (c + 1) * chunk); i++) fn(i);
    };
    if (workers) workers->each(parts, part);
    else for (int c = 0; c < parts; c++) part(c);
  }
};
struct Out {
  float* obs;
  uint8_t* mask;
  int32_t* player;
  float* priv;
  int32_t* turn;
  void emit(const Game& g, int i) const {
    if (obs) observe(g, g.decision, obs + (size_t)i * OBS);
    if (mask) legal(g, mask + (size_t)i * NUM_ACTIONS);
    if (player) player[i] = g.decision;
    if (priv) observe_hidden(g, g.decision, priv + (size_t)i * PRIV_F);
    if (turn) turn[i] = g.turn;
  }
};

}  // namespace cc

// ---------------------------------------------------------------------------------------------------------------
// search: Gumbel root selection with sequential halving (Danihelka et al. 2022), PUCT below the root, explicit
// chance nodes for rolls/draws/steals, several deals of the opponent's hidden cards ("worlds"), and batched leaf
// evaluation by the caller's network. Values are stored from seat 0's point of view.
namespace cs {
using namespace cc;

const char* CONFIG_LAYOUT =
    "sims,c_puct,gumbel,gumbel_m,gumbel_scale,c_visit,c_scale,dets,pending,seed,threads,"
    "dirichlet_alpha,dirichlet_frac,fpu_reduction,chance_sampled,obs_version,q_span";
constexpr int CONFIG_N = 17;
struct Config {
  double sims = 256, c_puct = 1.5, gumbel = 1, gumbel_m = 16, gumbel_scale = 1.0, c_visit = 50.0, c_scale = 0.1,
         dets = 4, pending = 16, seed = 0, threads = 1, dirichlet_alpha = 0, dirichlet_frac = 0.25,
         fpu_reduction = 0.0, chance_sampled = 0, obs_version = 2,
         q_span = 0;  // > 0: the root's Q range for sigma is fixed at this (2: values in [-1, 1]); 0: min-max
  double* at(int i) { return &sims + i; }
  int n_sims() const { return std::max(0, (int)sims); }
  int n_pending() const { return std::max(1, (int)pending); }
};
static_assert(sizeof(Config) == CONFIG_N * sizeof(double), "Config is a flat array of doubles");

enum Kind : int8_t { LEAF = 0, DECIDE = 1, CHANCE = 2, END_NODE = 3 };
struct Node {
  int32_t parent = -1, game = -1, edge0 = 0, visits = 0, vloss = 0;
  int16_t nedges = 0, action = -1;
  int8_t kind = LEAF, player = -1, waiting = 0, only = 0;
  float end_value = 0;
  double wsum = 0;
};
struct Edge {
  int32_t child;
  float prior;
  int16_t action;
};
struct World {
  std::vector<Node> nodes;
  std::vector<Edge> edges;
  std::vector<Game> games;
};
struct Leaf {
  int32_t world, node;
};

double value_of(const World& W, int c, int& visits) {  // mean value of a child, skipping through forced moves
  visits = W.nodes[c].visits;
  if (!visits) return 0.0;
  while (W.nodes[c].kind == DECIDE && W.nodes[c].only) {
    const int next = W.edges[W.nodes[c].edge0].child;
    if (next < 0 || !W.nodes[next].visits) break;
    c = next;
  }
  const Node& n = W.nodes[c];
  if (n.kind == END_NODE) return n.end_value;
  if (n.kind == CHANCE) {
    double mass = 0, v = 0;
    for (int e = n.edge0; e < n.edge0 + n.nedges; e++) {
      const int ch = W.edges[e].child;
      if (ch >= 0 && W.nodes[ch].visits) mass += W.edges[e].prior, v += W.edges[e].prior * W.nodes[ch].wsum / W.nodes[ch].visits;
    }
    if (mass > 0) return v / mass;
  }
  return n.wsum / n.visits;
}

int add_state(World& W, int parent, const Game& g) {
  W.nodes.emplace_back();
  const int id = (int)W.nodes.size() - 1;
  Node& n = W.nodes.back();
  n.parent = parent;
  uint8_t m[NUM_ACTIONS];
  const int count = g.phase == OVER ? 0 : legal(g, m);
  if (count == 0) {
    n.kind = END_NODE;
    n.end_value = g.phase != OVER || g.winner < 0 ? 0.f : g.winner == 0 ? 1.f : -1.f;
    return id;
  }
  n.player = g.decision;
  n.game = (int)W.games.size();
  W.games.push_back(g);
  n.edge0 = (int)W.edges.size();
  n.nedges = (int16_t)count;
  for (int a = 0; a < NUM_ACTIONS; a++)
    if (m[a]) W.edges.push_back({-1, count == 1 ? 1.f : 0.f, (int16_t)a});
  if (count == 1) n.kind = DECIDE, n.only = 1;
  return id;
}

int expand(World& W, int node, int e) {
  const Node n = W.nodes[node];
  const int a = W.edges[e].action;
  int child;
  if (n.kind == CHANCE) {
    Game g = W.games[n.game];
    apply_outcome(g, n.action, a);
    child = add_state(W, node, g);
  } else {
    int8_t code[MAX_OUT];
    double prob[MAX_OUT];
    const int k = outcomes(W.games[n.game], a, code, prob);
    if (k >= 2) {
      W.nodes.emplace_back();
      child = (int)W.nodes.size() - 1;
      Node& c = W.nodes.back();
      c.parent = node, c.kind = CHANCE, c.game = n.game, c.action = (int16_t)a;
      c.edge0 = (int)W.edges.size(), c.nedges = (int16_t)k;
      for (int i = 0; i < k; i++) W.edges.push_back({-1, (float)prob[i], (int16_t)code[i]});
    } else {
      Game g = W.games[n.game];
      apply_outcome(g, a, k == 1 ? code[0] : -1);
      child = add_state(W, node, g);
    }
  }
  W.edges[e].child = child;
  return child;
}

int puct(const World& W, int node, const Config& cfg, double scale) {
  const Node& n = W.nodes[node];
  const double sign = n.player == 0 ? 1.0 : -1.0;
  double seen = 0;
  for (int e = n.edge0; e < n.edge0 + n.nedges; e++)
    if (W.edges[e].child >= 0) seen += W.nodes[W.edges[e].child].visits + W.nodes[W.edges[e].child].vloss;
  const double fpu = (n.visits ? sign * n.wsum / n.visits : 0.0) - cfg.fpu_reduction;
  const double explore = scale * cfg.c_puct * std::sqrt(seen + 1.0);
  int best = n.edge0;
  double top = -1e300;
  for (int e = n.edge0; e < n.edge0 + n.nedges; e++) {
    double q = fpu;
    int tries = 0;
    if (W.edges[e].child >= 0) {
      int v;
      const double val = value_of(W, W.edges[e].child, v);
      const int vl = W.nodes[W.edges[e].child].vloss;
      tries = v + vl;
      if (tries > 0) q = (sign * val * v - vl) / tries;
    }
    const double s = q + explore * W.edges[e].prior / (1.0 + tries);
    if (s > top) top = s, best = e;
  }
  return best;
}

struct Search {
  bool active = false, done = true, ready = false;
  int me = 0, observer = 0, nroot = 0, nworlds = 0, chosen = -1;
  int16_t acts[NUM_ACTIONS];
  double prior[NUM_ACTIONS], explore_prior[NUM_ACTIONS], logp[NUM_ACTIONS], noise[NUM_ACTIONS], net_value = 0;
  int nvp = 0;
  double vp_prob[26];
  std::vector<int8_t> hands;
  std::vector<double> hand_prob;
  double opp_scale = 1;
  std::vector<World> worlds;
  std::vector<int32_t> target;  // the halving schedule: visit count the next root pick must have
  std::vector<uint8_t> barrier;
  uint64_t rng = 0, roots = 0;
  int issued = 0, completed = 0, inflight = 0, row0 = 0;
  std::vector<Leaf> leaves;
  int64_t evals = 0, collisions = 0, waits = 0, depth_sum = 0;
  int max_depth = 0;

  int pick_outcome(const World& W, int node, const Config& cfg) {
    const Node& n = W.nodes[node];
    int best = n.edge0 + n.nedges - 1;
    if (cfg.chance_sampled) {
      double u = rnd01(rng);
      for (int e = n.edge0; e < n.edge0 + n.nedges; e++)
        if ((u -= W.edges[e].prior) < 0) {
          best = e;
          break;
        }
    } else {  // the outcome furthest below its share of visits
      double top = -1;
      for (int e = n.edge0; e < n.edge0 + n.nedges; e++) {
        const int c = W.edges[e].child;
        const double s = W.edges[e].prior / ((c < 0 ? 0 : W.nodes[c].visits + W.nodes[c].vloss) + 1.0);
        if (s > top) top = s, best = e;
      }
    }
    const int c = W.edges[best].child;
    return c >= 0 && W.nodes[c].kind == LEAF && W.nodes[c].waiting ? -1 : best;
  }

  enum Stop { AT_LEAF, AT_END, BLOCKED };
  Stop descend(World& W, int first, const Config& cfg, int& node, int& depth) {
    int e = W.nodes[0].edge0 + first;
    node = 0, depth = 0;
    for (;;) {
      const int c = W.edges[e].child >= 0 ? W.edges[e].child : expand(W, node, e);
      node = c, depth++;
      const Node& n = W.nodes[c];
      if (n.kind == END_NODE) return AT_END;
      if (n.kind == LEAF) return n.waiting ? BLOCKED : AT_LEAF;
      if (n.kind == CHANCE) {
        if ((e = pick_outcome(W, c, cfg)) < 0) return BLOCKED;
      } else {
        e = n.only ? n.edge0 : puct(W, c, cfg, n.player != me ? opp_scale : 1.0);
      }
    }
  }

  void edge_stats(int i, int& n, int& vl, double& q) const {
    n = vl = 0;
    double sum = 0;
    const double sign = me == 0 ? 1.0 : -1.0;
    for (int d = 0; d < nworlds; d++) {
      const World& W = worlds[d];
      const int c = W.edges[W.nodes[0].edge0 + i].child;
      if (c < 0) continue;
      int v;
      const double val = value_of(W, c, v);
      vl += W.nodes[c].vloss, n += v, sum += v * sign * val;
    }
    q = n ? sum / n : 0.0;
  }
  void stats(int* n, int* vl, double* q) const {
    for (int i = 0; i < nroot; i++) edge_stats(i, n[i], vl[i], q[i]);
  }

  // completed Q, rescaled (sigma in the paper); unvisited moves get the mixed value of the visited ones
  void sigma(const Config& cfg, const int* n, const double* q, double* out) const {
    int total = 0, most = 0;
    double mass = 0, pq = 0;
    for (int i = 0; i < nroot; i++) {
      total += n[i], most = std::max(most, n[i]);
      if (n[i]) mass += std::max(prior[i], 1e-300), pq += std::max(prior[i], 1e-300) * q[i];
    }
    const double mixed = mass > 0 ? (net_value + total * pq / mass) / (total + 1) : net_value;
    double lo = 1e300, hi = -1e300;
    for (int i = 0; i < nroot; i++) {
      out[i] = n[i] ? q[i] : mixed;
      lo = std::min(lo, out[i]), hi = std::max(hi, out[i]);
    }
    const double span = cfg.q_span > 0 ? cfg.q_span : std::max(hi - lo, 1e-8), scale = (cfg.c_visit + most) * cfg.c_scale;
    for (int i = 0; i < nroot; i++) out[i] = scale * (out[i] - lo) / span;
  }

  void schedule(int m, int sims) {
    target.clear(), barrier.clear();
    if (m <= 1) {
      for (int k = 0; k < sims; k++) target.push_back(k), barrier.push_back(0);
      return;
    }
    const int rounds = (int)std::ceil(std::log2((double)m));
    std::vector<int> visits(m, 0);
    int keep = m, before = m;
    for (bool first = true; (int)target.size() < sims; first = false) {
      const int each = std::max(1, sims / (rounds * keep));
      const bool cut = !first && keep < before;
      for (int j = 0; j < each; j++) {
        for (int i = 0; i < keep; i++) target.push_back(visits[i]), barrier.push_back(cut && j == 0 && i == 0);
        for (int i = 0; i < keep; i++) visits[i]++;
      }
      before = keep;
      keep = std::max(2, keep / 2);
    }
    target.resize(sims), barrier.resize(sims);
  }

  int pick_root(const Config& cfg) {
    if (cfg.gumbel) {
      const int k = issued;
      if (k >= (int)target.size()) return -1;
      if (barrier[k] && inflight > 0) return waits++, -1;
      int n[NUM_ACTIONS], vl[NUM_ACTIONS];
      double q[NUM_ACTIONS], sg[NUM_ACTIONS];
      stats(n, vl, q);
      sigma(cfg, n, q, sg);
      int best = -1, any = 0;
      double top = -1e300, any_top = -1e300;
      for (int i = 0; i < nroot; i++) {
        const double s = noise[i] + logp[i] + sg[i];
        if (n[i] + vl[i] == target[k] && s > top) top = s, best = i;
        if (s > any_top) any_top = s, any = i;
      }
      return best >= 0 ? best : any;
    }
    if (issued >= cfg.n_sims()) return -1;
    int n[NUM_ACTIONS], vl[NUM_ACTIONS];
    double q[NUM_ACTIONS], seen = 0, w = 0, v = 0;
    stats(n, vl, q);
    for (int i = 0; i < nroot; i++) seen += n[i] + vl[i];
    for (int d = 0; d < nworlds; d++) w += worlds[d].nodes[0].visits, v += worlds[d].nodes[0].wsum;
    const double fpu = (me == 0 ? 1.0 : -1.0) * (w > 0 ? v / w : 0.0) - cfg.fpu_reduction;
    const double explore = cfg.c_puct * std::sqrt(seen + 1.0);
    int best = 0;
    double top = -1e300;
    for (int i = 0; i < nroot; i++) {
      const int t = n[i] + vl[i];
      const double s = (t ? (q[i] * n[i] - vl[i]) / t : fpu) + explore * explore_prior[i] / (1.0 + t);
      if (s > top) top = s, best = i;
    }
    return best;
  }

  int pick_world(int i) const {  // the deal where this root move has been tried least
    int best = 0, fewest = 1 << 30;
    for (int t = 0; t < nworlds; t++) {
      const int d = (t + issued) % nworlds;
      const int c = worlds[d].edges[worlds[d].nodes[0].edge0 + i].child;
      const int tries = c < 0 ? 0 : worlds[d].nodes[c].visits + worlds[d].nodes[c].vloss;
      if (tries < fewest) fewest = tries, best = d;
    }
    return best;
  }

  int decide(const Config& cfg) const {
    if (!nroot) return -1;
    int n[NUM_ACTIONS], vl[NUM_ACTIONS], best = 0;
    double q[NUM_ACTIONS], sg[NUM_ACTIONS];
    stats(n, vl, q);
    if (cfg.gumbel) {
      sigma(cfg, n, q, sg);
      const int most = *std::max_element(n, n + nroot);
      double top = -1e300;
      for (int i = 0; i < nroot; i++)
        if (n[i] == most && noise[i] + logp[i] + sg[i] > top) top = noise[i] + logp[i] + sg[i], best = i;
    } else {
      for (int i = 1; i < nroot; i++)
        if (n[i] > n[best] || (n[i] == n[best] && prior[i] > prior[best])) best = i;
    }
    return acts[best];
  }

  void finish_if_done(const Config& cfg) {
    if (!done && ready && inflight == 0 && issued >= cfg.n_sims()) done = true, chosen = decide(cfg);
  }

  static void backup(World& W, int node, double v, bool was_waiting) {
    int c = node;
    while (c >= 0) {
      Node& n = W.nodes[c];
      n.visits++;
      n.wsum += v;
      if (was_waiting && c > 0) n.vloss--;
      c = n.parent;
    }
  }

  void start(const Config& cfg, const float* logits, double v) {
    ready = true, inflight = 0, evals++;
    softmax(logits, acts, nroot, prior);
    for (int i = 0; i < nroot; i++) logp[i] = std::log(std::max(prior[i], 1e-300)), explore_prior[i] = prior[i];
    net_value = v;
    for (World& W : worlds) {
      if (&W - worlds.data() >= nworlds) break;
      Node& r = W.nodes[0];
      for (int i = 0; i < nroot; i++) W.edges[r.edge0 + i].prior = (float)prior[i];
      r.kind = DECIDE, r.visits = 1, r.wsum = me == 0 ? v : -v;
    }
    if (cfg.gumbel) {
      for (int i = 0; i < nroot; i++) noise[i] = cfg.gumbel_scale * -std::log(-std::log(rnd_open(rng)));
      schedule(std::min((int)std::max(1.0, cfg.gumbel_m), nroot), cfg.n_sims());
    } else if (cfg.dirichlet_alpha > 0 && cfg.dirichlet_frac > 0) {
      double eta[NUM_ACTIONS], sum = 0;
      for (int i = 0; i < nroot; i++) sum += eta[i] = gamma(cfg.dirichlet_alpha);
      for (int i = 0; i < nroot; i++)
        explore_prior[i] = (1 - cfg.dirichlet_frac) * prior[i] + cfg.dirichlet_frac * (sum > 0 ? eta[i] / sum : 1.0 / nroot);
    }
  }

  static void softmax(const float* logits, const int16_t* a, int n, double* p) {
    double mx = -1e300, sum = 0;
    for (int k = 0; k < n; k++)
      if (std::isfinite(logits[a[k]])) mx = std::max(mx, (double)logits[a[k]]);
    for (int k = 0; k < n; k++) sum += p[k] = std::isfinite(logits[a[k]]) && mx > -1e300 ? std::exp(logits[a[k]] - mx) : 0.0;
    for (int k = 0; k < n; k++) p[k] = sum > 0 ? p[k] / sum : 1.0 / n;
  }

  double gamma(double shape) {  // Marsaglia and Tsang's squeeze method; shape < 1 boosted by U^(1/shape)
    if (shape < 1) {
      const double g = gamma(shape + 1);
      return g * std::pow(rnd_open(rng), 1.0 / shape);
    }
    const double d = shape - 1.0 / 3, c = 1.0 / std::sqrt(9 * d);
    while (true) {
      const double radius = std::sqrt(-2.0 * std::log(rnd_open(rng)));
      const double z = radius * std::cos(2.0 * M_PI * rnd_open(rng));  // a standard normal (Box-Muller)
      const double t = 1 + c * z;
      if (t <= 0) continue;
      const double v = t * t * t, u = rnd_open(rng), z2 = z * z;
      if (u < 1 - 0.0331 * z2 * z2) return d * v;
      if (std::log(u) < 0.5 * z2 + d * (1 - v + std::log(v))) return d * v;
    }
  }

  void gather(const Config& cfg) {
    leaves.clear();
    if (!active || done) return;
    if (!ready) {  // the root itself needs the network first
      if (!inflight) leaves.push_back({-1, 0}), inflight = 1;
      return;
    }
    for (int k = 0; k < cfg.n_pending() && issued < cfg.n_sims(); k++) {
      const int i = pick_root(cfg);
      if (i < 0) break;
      const int d = pick_world(i);
      World& W = worlds[d];
      int node, depth;
      const Stop stop = descend(W, i, cfg, node, depth);
      if (stop == BLOCKED) {
        collisions++;
        break;
      }
      issued++, depth_sum += depth, max_depth = std::max(max_depth, depth);
      if (stop == AT_END) {
        backup(W, node, W.nodes[node].end_value, false);
        completed++;
        continue;
      }
      W.nodes[node].waiting = 1;
      for (int c = node; c > 0; c = W.nodes[c].parent) W.nodes[c].vloss++;
      inflight++;
      leaves.push_back({d, node});
    }
    finish_if_done(cfg);
  }

  void rows(int idx, float* obs, uint8_t* mask, int32_t* owner) const {
    for (size_t j = 0; j < leaves.size(); j++) {
      const size_t row = (size_t)row0 + j;
      const World& W = worlds[std::max(0, leaves[j].world)];
      const Node& n = W.nodes[leaves[j].node];
      if (obs) observe(W.games[n.game], leaves[j].world < 0 ? me : n.player, obs + row * OBS);
      if (mask) {
        uint8_t* m = mask + row * NUM_ACTIONS;
        std::memset(m, 0, NUM_ACTIONS);
        for (int e = n.edge0; e < n.edge0 + n.nedges; e++) m[W.edges[e].action] = 1;
      }
      if (owner) owner[row] = idx;
    }
  }

  void absorb(const Config& cfg, const float* logits, const float* values) {
    double p[NUM_ACTIONS];
    int16_t a[NUM_ACTIONS];
    for (size_t j = 0; j < leaves.size(); j++) {
      const size_t row = (size_t)row0 + j;
      const float* lg = logits + row * NUM_ACTIONS;
      const double v = std::isfinite(values[row]) ? std::max(-1.0, std::min(1.0, (double)values[row])) : 0.0;
      if (leaves[j].world < 0) {
        start(cfg, lg, v);
        continue;
      }
      World& W = worlds[leaves[j].world];
      Node& n = W.nodes[leaves[j].node];
      for (int k = 0; k < n.nedges; k++) a[k] = W.edges[n.edge0 + k].action;
      softmax(lg, a, n.nedges, p);
      for (int k = 0; k < n.nedges; k++) W.edges[n.edge0 + k].prior = (float)p[k];
      n.kind = DECIDE, n.waiting = 0;
      backup(W, leaves[j].node, n.player == 0 ? v : -v, true);
      inflight--, completed++, evals++;
    }
    leaves.clear();
    finish_if_done(cfg);
  }

  int set_root(const Config& cfg, int slot, const Game& real, int obs_seat) {
    active = true, done = false, ready = false;
    issued = completed = inflight = 0, chosen = -1;
    leaves.clear(), target.clear(), barrier.clear();
    evals = collisions = waits = depth_sum = 0, max_depth = 0;
    rng = (uint64_t)cfg.seed * 0x9E3779B97F4A7C15ULL + (uint64_t)slot * 0xD1B54A32D192ED03ULL +
          roots++ * 0x94D049BB133111EBULL + 1;
    rnd(rng);
    observer = obs_seat, me = real.decision, nroot = nworlds = 0;
    if (real.phase == OVER) return done = true, 0;
    uint8_t m[NUM_ACTIONS];
    legal(real, m);
    for (int a = 0; a < NUM_ACTIONS; a++)
      if (m[a]) acts[nroot++] = (int16_t)a;
    if (nroot <= 1) {
      done = true, chosen = nroot ? acts[0] : -1;
      return nroot;
    }
    const int dets = std::max(0, (int)cfg.dets);
    nworlds = dets == 0 || hidden_devs(real.pl[1 - obs_seat]) == 0 ? 1 : dets;
    if ((int)worlds.size() < nworlds) worlds.resize(nworlds);
    for (int d = 0; d < nworlds; d++) {
      World& W = worlds[d];
      W.nodes.clear(), W.edges.clear(), W.games.clear();
      Game g = real;
      for (int attempt = 0; attempt < 16; attempt++) {  // a deal that leaves the same moves legal
        g = real;
        g.rng = rnd(rng);
        if (dets == 0) break;
        if (!hand_prob.empty()) deal_hand(g, obs_seat, rng, hands.data(), hand_prob.data(), (int)hand_prob.size());
        else if (nvp > 0) deal_vp(g, obs_seat, rng, vp_prob, nvp);
        else deal_uniform(g, obs_seat, rng);
        uint8_t wm[NUM_ACTIONS];
        legal(g, wm);
        if (!std::memcmp(wm, m, NUM_ACTIONS)) break;
        if (attempt == 15) g = real, g.rng = rnd(rng);
      }
      W.games.push_back(g);
      W.nodes.emplace_back();
      Node& r = W.nodes.back();
      r.player = (int8_t)me, r.game = 0, r.edge0 = 0, r.nedges = (int16_t)nroot;
      for (int k = 0; k < nroot; k++) W.edges.push_back({-1, 0.f, acts[k]});
    }
    return nroot;
  }
};

struct Pool {
  Config cfg;
  std::vector<Search> s;
  Workers* workers = nullptr;
  ~Pool() { delete workers; }
  void each(const std::function<void(int)>& fn) {
    const int n = (int)s.size();
    if (!workers) {
      for (int i = 0; i < n; i++) fn(i);
      return;
    }
    workers->each(n, fn);
  }
};
Config config_from(const double* v) {
  Config c;
  if (v)
    for (int i = 0; i < CONFIG_N; i++) *c.at(i) = v[i];
  c.obs_version = 2;
  return c;
}

}  // namespace cs

// ---------------------------------------------------------------------------------------------------------------
// C ABI
using namespace cc;
using cs::Pool;

EXPORT int catan_obs_dim() { return OBS; }
EXPORT int catan_priv_dim() { return PRIV_F; }
EXPORT int catan_final_dim() { return FINAL; }
EXPORT int catan_num_actions() { return NUM_ACTIONS; }
EXPORT int catan_info_dim() { return INFO; }
EXPORT int catan_cfg_dim() { return CFG_N; }
EXPORT int catan_state_size() { return state_size(); }
EXPORT const char* catan_state_layout() { return STATE_LAYOUT; }
EXPORT const char* catan_feature_layout() { return FEATURE_LAYOUT; }
EXPORT void catan_feature_dims(int32_t* o) {
  const int32_t d[7] = {NODES, NODE_F, EDGES, EDGE_F, TILES, TILE_F, GLOB_F};
  std::memcpy(o, d, sizeof d);
}
EXPORT void catan_topology(int32_t* tile_nodes, int32_t* edge_nodes, double* node_xy, double* tile_xy, int32_t* coast) {
  const Graph& B = G();
  for (int t = 0; t < TILES; t++)
    for (int k = 0; k < 6; k++) tile_nodes[6 * t + k] = B.tile_node[t][k];
  for (int e = 0; e < EDGES; e++) edge_nodes[2 * e] = B.edge_node[e][0], edge_nodes[2 * e + 1] = B.edge_node[e][1];
  for (int n = 0; n < NODES; n++) node_xy[2 * n] = B.node_xy[n][0], node_xy[2 * n + 1] = B.node_xy[n][1];
  for (int t = 0; t < TILES; t++) tile_xy[2 * t] = B.tile_xy[t][0], tile_xy[2 * t + 1] = B.tile_xy[t][1];
  for (int i = 0; i < COAST; i++) coast[i] = B.coast[i];
}

// games
EXPORT void* game_new(uint64_t seed, const int32_t* cfg) {
  G();
  Game* g = new Game();
  g->rules = rules_from(cfg);
  g->rng = seeded(seed, 12345);
  new_game(*g);
  return g;
}
EXPORT void game_free(void* p) { delete (Game*)p; }
EXPORT void* game_clone(void* p) { return new Game(*(Game*)p); }
EXPORT void game_copy(void* dst, void* src) { *(Game*)dst = *(Game*)src; }
EXPORT void game_reset(void* p) { new_game(*(Game*)p); }
EXPORT void game_seed(void* p, uint64_t seed) { ((Game*)p)->rng = seeded(seed, 777); }
EXPORT int game_legal(void* p, uint8_t* mask) { return legal(*(Game*)p, mask); }
EXPORT void game_apply(void* p, int a) { apply(*(Game*)p, a); }
EXPORT void game_auto_forced(void* p) { play_forced(*(Game*)p); }
EXPORT void game_obs(void* p, int player, float* out) { observe(*(Game*)p, player, out); }
EXPORT void game_priv(void* p, int player, float* out) { observe_hidden(*(Game*)p, player, out); }
EXPORT void game_info(void* p, int32_t* out) { write_info(*(Game*)p, out); }
EXPORT void game_final(void* p, int32_t* out) { write_final(*(Game*)p, out); }
EXPORT int game_decision(void* p) { return ((Game*)p)->decision; }
EXPORT int game_phase(void* p) { return ((Game*)p)->phase; }
EXPORT int game_winner(void* p) { return ((Game*)p)->winner; }
EXPORT int game_public_vp(void* p, int player) { return public_vp(*(Game*)p, player); }
EXPORT int game_total_vp(void* p, int player) { return total_vp(*(Game*)p, player); }
EXPORT int game_longest_road(void* p, int player) { return longest(((Game*)p)->owner, ((Game*)p)->road, player); }
EXPORT void game_next_roll_dist(void* p, int roller, double* out) { roll_odds(*(Game*)p, roller, out); }
EXPORT void game_get_state(void* p, int32_t* out) { save(*(Game*)p, out); }
EXPORT void game_set_state(void* p, const int32_t* in) { load(*(Game*)p, in); }
EXPORT void game_set_config(void* p, const int32_t* cfg) { ((Game*)p)->rules = rules_from(cfg); }
EXPORT void game_determinize(void* p, int observer, uint64_t seed) {
  uint64_t rng = seeded(seed, 99);
  deal_uniform(*(Game*)p, observer, rng);
}
EXPORT int game_chance_outcomes(void* p, int a, int32_t* codes, double* probs) {
  int8_t c[MAX_OUT];
  const int n = outcomes(*(Game*)p, a, c, probs);
  for (int k = 0; k < n; k++) codes[k] = c[k];
  return n;
}
EXPORT int game_apply_outcome(void* p, int a, int outcome) {
  Game& g = *(Game*)p;
  if (chance_kind(g, a)) {
    int8_t c[MAX_OUT];
    double pr[MAX_OUT];
    const int n = outcomes(g, a, c, pr);
    if (std::find(c, c + n, (int8_t)outcome) == c + n) return -1;
  }
  apply_outcome(g, a, outcome);
  return 0;
}

// batches
EXPORT void* venv_create(int n, uint64_t seed, const int32_t* cfg, int threads) {
  G();
  Batch* b = new Batch();
  b->games.resize(n);
  const Rules r = rules_from(cfg);
  for (int i = 0; i < n; i++) {
    Game& g = b->games[i];
    g.rules = r;
    g.rng = seeded(seed, (uint64_t)i * 0xD1B54A32D192ED03ULL + 1);
    new_game(g);
  }
  if (threads > 1) b->workers = new Workers(threads);
  return b;
}
EXPORT void venv_free(void* p) { delete (Batch*)p; }
EXPORT void venv_reset_ex(void* p, float* obs, uint8_t* mask, int32_t* player, float* priv, int32_t* turn) {
  Batch* b = (Batch*)p;
  const Out out{obs, mask, player, priv, turn};
  b->each((int)b->games.size(), 32, [&](int i) {
    Game& g = b->games[i];
    new_game(g);
    if (g.rules.auto_forced) play_forced(g);
    out.emit(g, i);
  });
}
EXPORT void venv_step_ex(void* p, const int32_t* actions, float* obs, uint8_t* mask, int32_t* player, int32_t* done,
                         int32_t* info, float* priv, int32_t* final_state, int32_t* turn) {
  Batch* b = (Batch*)p;
  const Out out{obs, mask, player, priv, turn};
  b->each((int)b->games.size(), 32, [&](int i) {
    Game& g = b->games[i];
    apply(g, actions[i]);
    if (g.rules.auto_forced) play_forced(g);
    done[i] = g.phase == OVER;
    if (done[i]) {
      write_info(g, info + (size_t)i * INFO);
      if (final_state) write_final(g, final_state + (size_t)i * FINAL);
      new_game(g);
      if (g.rules.auto_forced) play_forced(g);
    }
    out.emit(g, i);
  });
}
EXPORT void venv_obs(void* p, float* obs) {
  Batch* b = (Batch*)p;
  b->each((int)b->games.size(), 32, [&](int i) { observe(b->games[i], b->games[i].decision, obs + (size_t)i * OBS); });
}
EXPORT void venv_get_state(void* p, int i, int32_t* out) { save(((Batch*)p)->games[i], out); }
EXPORT void venv_set_states(void* p, const int32_t* idx, int n, const int32_t* states, const uint64_t* seeds,
                            const int32_t* observers, float* obs, uint8_t* mask, int32_t* player, int32_t* turn) {
  Batch* b = (Batch*)p;
  const Out out{obs, mask, player, nullptr, turn};
  const size_t size = (size_t)state_size();
  b->each(n, 8, [&](int j) {
    Game& g = b->games[idx[j]];
    load(g, states + j * size);
    g.rng = seeded(seeds[j], 4242);
    if (observers && observers[j] >= 0) {
      if (b->nvp > 0) deal_vp(g, observers[j], g.rng, b->vp_prob, b->nvp);
      else deal_uniform(g, observers[j], g.rng);
    }
    if (g.rules.auto_forced) play_forced(g);
    out.emit(g, idx[j]);
  });
}
EXPORT void venv_set_vp_belief(void* p, const double* prob, int n) {
  Batch* b = (Batch*)p;
  b->nvp = std::max(0, std::min(n, 26));
  std::copy(prob, prob + b->nvp, b->vp_prob);
}

// search
EXPORT const char* search_cfg_layout() { return cs::CONFIG_LAYOUT; }
EXPORT int search_cfg_dim() { return cs::CONFIG_N; }
EXPORT void search_cfg_defaults(double* out) {
  cs::Config c;
  for (int i = 0; i < cs::CONFIG_N; i++) out[i] = *c.at(i);
}
EXPORT void* search_create(int n, const double* cfg) {
  G();
  Pool* P = new Pool();
  P->cfg = cs::config_from(cfg);
  P->s.resize(n);
  if ((int)P->cfg.threads > 1 && n > 1) P->workers = new Workers((int)P->cfg.threads);
  return P;
}
EXPORT void search_free(void* p) { delete (Pool*)p; }
EXPORT int search_size(void* p) { return (int)((Pool*)p)->s.size(); }
EXPORT int search_max_rows(void* p) { return (int)((Pool*)p)->s.size() * ((Pool*)p)->cfg.n_pending(); }
EXPORT void search_configure(void* p, const double* cfg) {
  Pool* P = (Pool*)p;
  const double threads = P->cfg.threads;
  P->cfg = cs::config_from(cfg);
  P->cfg.threads = threads;
}
EXPORT int search_set_root(void* p, int i, void* game, int observer) {
  Pool* P = (Pool*)p;
  return P->s[i].set_root(P->cfg, i, *(Game*)game, observer);
}
EXPORT void search_set_roots_venv(void* p, void* venv, const int32_t* env_idx, int n) {
  Pool* P = (Pool*)p;
  for (int j = 0; j < (int)P->s.size(); j++) {
    if (j < n) {
      const Game& g = ((Batch*)venv)->games[env_idx[j]];
      P->s[j].set_root(P->cfg, j, g, g.decision);
    } else {
      P->s[j].active = false, P->s[j].done = true;
    }
  }
}
EXPORT void search_set_vp_belief(void* p, int i, const double* prob, int n) {
  cs::Search& s = ((Pool*)p)->s[i];
  s.nvp = std::max(0, std::min(n, 26));
  std::copy(prob, prob + s.nvp, s.vp_prob);
}
EXPORT void search_set_dev_belief(void* p, int i, const int8_t* hands, const double* prob, int n) {
  cs::Search& s = ((Pool*)p)->s[i];
  n = std::max(0, n);
  s.hands.assign(hands, hands + DEVS * n);
  s.hand_prob.assign(prob, prob + n);
}
EXPORT void search_set_opp_puct(void* p, int i, double scale) { ((Pool*)p)->s[i].opp_scale = scale > 0 ? scale : 1.0; }
EXPORT void search_deactivate(void* p, int i) {
  cs::Search& s = ((Pool*)p)->s[i];
  s.active = false, s.done = true;
  s.leaves.clear();
}
EXPORT int search_collect(void* p, float* obs, uint8_t* mask, int32_t* row_search) {
  Pool* P = (Pool*)p;
  int rows = 0;
  for (;;) {
    P->each([&](int i) { P->s[i].gather(P->cfg); });
    rows = 0;
    bool running = false;
    for (cs::Search& s : P->s) s.row0 = rows, rows += (int)s.leaves.size(), running |= s.active && !s.done;
    if (rows || !running) break;
  }
  if (rows) P->each([&](int i) { P->s[i].rows(i, obs, mask, row_search); });
  return rows;
}
EXPORT void search_apply(void* p, const float* logits, const float* values) {
  Pool* P = (Pool*)p;
  P->each([&](int i) { P->s[i].absorb(P->cfg, logits, values); });
}
EXPORT int search_done(void* p, int i) { return ((Pool*)p)->s[i].done; }
EXPORT int search_num_running(void* p) {
  int n = 0;
  for (const cs::Search& s : ((Pool*)p)->s) n += s.active && !s.done;
  return n;
}
EXPORT int search_result(void* p, int i, int32_t* visits, float* q, float* policy) {
  Pool* P = (Pool*)p;
  const cs::Search& s = P->s[i];
  if (visits) std::memset(visits, 0, NUM_ACTIONS * sizeof(int32_t));
  if (q) std::fill(q, q + NUM_ACTIONS, NAN);
  if (policy) std::memset(policy, 0, NUM_ACTIONS * sizeof(float));
  if (!s.ready || !s.nroot) {
    if (policy && s.chosen >= 0) policy[s.chosen] = 1;
    return s.chosen;
  }
  int n[NUM_ACTIONS], vl[NUM_ACTIONS], total = 0;
  double qq[NUM_ACTIONS], sg[NUM_ACTIONS];
  s.stats(n, vl, qq);
  for (int k = 0; k < s.nroot; k++) {
    total += n[k];
    if (visits) visits[s.acts[k]] = n[k];
    if (q && n[k]) q[s.acts[k]] = (float)qq[k];
  }
  if (policy && P->cfg.gumbel) {  // the improved policy: softmax(log prior + sigma(completed Q))
    s.sigma(P->cfg, n, qq, sg);
    double mx = -1e300, z = 0;
    for (int k = 0; k < s.nroot; k++) mx = std::max(mx, s.logp[k] + sg[k]);
    for (int k = 0; k < s.nroot; k++) z += std::exp(s.logp[k] + sg[k] - mx);
    for (int k = 0; k < s.nroot; k++) policy[s.acts[k]] = (float)(std::exp(s.logp[k] + sg[k] - mx) / z);
  } else if (policy) {
    for (int k = 0; k < s.nroot; k++) policy[s.acts[k]] = (float)(total ? (double)n[k] / total : s.prior[k]);
  }
  return s.chosen;
}
EXPORT void search_stats(void* p, int i, double* out) {
  const cs::Search& s = ((Pool*)p)->s[i];
  int64_t nodes = 0, chance = 0, bytes = 0;
  double w = 0, v = 0;
  for (int d = 0; d < s.nworlds; d++) {
    const cs::World& W = s.worlds[d];
    nodes += (int64_t)W.nodes.size();
    for (const cs::Node& n : W.nodes) chance += n.kind == cs::CHANCE;
    bytes += (int64_t)(W.nodes.capacity() * sizeof(cs::Node) + W.edges.capacity() * sizeof(cs::Edge) +
                       W.games.capacity() * sizeof(Game));
    if (!W.nodes.empty()) w += W.nodes[0].visits, v += W.nodes[0].wsum;
  }
  const double o[12] = {(double)s.completed, (double)s.evals, (double)nodes, (double)chance, (double)s.nworlds,
                        (double)s.max_depth, s.issued ? (double)s.depth_sum / s.issued : 0.0, (double)s.collisions,
                        (double)s.waits, s.net_value, w > 0 ? (s.me == 0 ? 1 : -1) * v / w : 0.0, (double)bytes};
  std::memcpy(out, o, sizeof o);
}
EXPORT int search_check(void* p, int i) {  // tree invariants, for tests (0 = fine)
  const cs::Search& s = ((Pool*)p)->s[i];
  if (s.inflight) return 1;
  int64_t root = 0;
  for (int d = 0; d < s.nworlds; d++) {
    const cs::World& W = s.worlds[d];
    for (int k = 0; k < (int)W.nodes.size(); k++) {
      const cs::Node& n = W.nodes[k];
      if (n.vloss) return 2;
      if (n.waiting) return 3;
      if (std::fabs(n.wsum) > n.visits + 1e-6) return 7;
      if (n.kind == cs::END_NODE) continue;
      if (n.kind == cs::LEAF) {
        if (s.ready || k) return 5;
        continue;
      }
      int64_t sum = 0;
      for (int e = n.edge0; e < n.edge0 + n.nedges; e++) {
        const int c = W.edges[e].child;
        if (c < 0) continue;
        if (W.nodes[c].parent != k) return 4;
        sum += W.nodes[c].visits;
      }
      if (n.visits != (n.kind == cs::DECIDE && !n.only) + sum) return 6;
      if (!k) root += sum;
    }
  }
  return s.ready && root != s.completed ? 8 : 0;
}
EXPORT int search_world_state(void* p, int i, int world, int32_t* out) {
  cs::Search& s = ((Pool*)p)->s[i];
  if (world < 0 || world >= s.nworlds || s.worlds[world].games.empty()) return -1;
  save(s.worlds[world].games[0], out);
  return 0;
}
EXPORT int search_root(void* p, int i, int32_t* action, double* prior, double* noise, double* info) {
  const cs::Search& s = ((Pool*)p)->s[i];
  for (int k = 0; k < s.nroot; k++) {
    if (action) action[k] = s.acts[k];
    if (prior) prior[k] = s.ready ? s.prior[k] : NAN;
    if (noise) noise[k] = !s.ready ? NAN : ((Pool*)p)->cfg.gumbel ? s.noise[k] : 0.0;
  }
  if (info) info[0] = s.me, info[1] = s.ready ? s.net_value : NAN;
  return s.nroot;
}
EXPORT int search_tree(void* p, int i, int world, int32_t* parent, int32_t* action, int8_t* kind, int8_t* player,
                       int32_t* visits, float* wsum) {
  const cs::Search& s = ((Pool*)p)->s[i];
  if (world < 0 || world >= s.nworlds) return -1;
  const cs::World& W = s.worlds[world];
  const int n = (int)W.nodes.size();
  if (action) {
    std::fill(action, action + n, -1);
    for (const cs::Node& nd : W.nodes)
      for (int e = nd.edge0; e < nd.edge0 + nd.nedges; e++)
        if (nd.kind != cs::END_NODE && W.edges[e].child >= 0) action[W.edges[e].child] = W.edges[e].action;
  }
  for (int k = 0; k < n; k++) {
    const cs::Node& nd = W.nodes[k];
    if (parent) parent[k] = nd.parent;
    if (kind) kind[k] = nd.kind;
    if (player) player[k] = nd.player;
    if (visits) visits[k] = nd.visits;
    if (wsum) wsum[k] = (float)nd.wsum;
  }
  return n;
}
