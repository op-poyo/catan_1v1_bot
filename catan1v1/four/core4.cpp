// 4-player Catan engine and batched max-n search, a port of engine.py / features.py / search.py for self-play speed.
// engine.py is the oracle: tests replay its games here and compare legal moves, states and features.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define API extern "C" __attribute__((visibility("default")))

namespace {
constexpr int NV = 54, NE = 72, NH = 19, NA = 300, MAXP = 4;
enum { SETUP_SETTLE, SETUP_ROAD, PRE_ROLL, DISCARD, ROBBER, STEAL, MAIN, FREE_ROAD, RESPOND, CONFIRM, OVER, NPHASE };
enum { KNIGHT, VPCARD, ROADB, YOP, MONO };
// action layout (same as engine.py)
constexpr int A_SETTLE = 0, A_ROAD = 54, A_CITY = 126, A_BUY = 180, A_KNIGHT = 181, A_ROADB = 182, A_YOP = 183,
              A_MONO = 198, A_ROLL = 203, A_END = 204, A_DISCARD = 205, A_ROBBER = 210, A_STEAL = 229, A_BANK = 233,
              A_OFFER = 253, A_ACCEPT = 293, A_DECLINE = 294, A_CONFIRM = 295, A_CANCEL = 299;
int YOP_A[15], YOP_B[15], OFF_N[40], OFF_G[40], OFF_T[40], BANK_G[20], BANK_T[20];
const int ROAD_C[5] = {1, 1, 0, 0, 0}, SETTLE_C[5] = {1, 1, 1, 1, 0}, CITY_C[5] = {0, 0, 0, 2, 3},
          DEV_C[5] = {0, 0, 1, 1, 1};
// topology, from Python (catan1v1.board.TOPOLOGY)
int HEXV[NH][6], EDGEV[NE][2], VHEX[NV][3], VHEXN[NV], VEDGE[NV][3], VEDGEN[NV], VNB[NV][3], VNBN[NV];
bool topo_ready = false;
int n_threads = 1;

// f(i) for i in [0, n), split over n_threads threads
template <class F>
void parallel(int n, F f) {
  int t = std::max(1, std::min(n_threads, n));
  if (t == 1) {
    for (int i = 0; i < n; i++) f(i);
    return;
  }
  std::vector<std::thread> ts;
  for (int k = 0; k < t; k++)
    ts.emplace_back([&, k] {
      for (int i = k; i < n; i += t) f(i);
    });
  for (auto& x : ts) x.join();
}

inline int pips(int n) { return (!n || n == 7) ? 0 : 6 - std::abs(7 - n); }

#define FIELDS(X)                                                                                                  \
  X(n, 1) X(vp_to_win, 1) X(discard_limit, 1) X(friendly, 1) X(friendly_max, 1) X(balanced, 1) X(max_offers, 1)    \
  X(max_turns, 1) X(hex_res, NH) X(hex_num, NH) X(vport, NV) X(hand, 20) X(dev, 20) X(dev_new, 20) X(played, 20)    \
  X(left, 12) X(discard_left, 4) X(road_len, 4) X(answers, 4) X(bank, 5) X(deck_n, 1) X(deck, 25) X(dice_n, 1)     \
  X(dice, 36) X(node_owner, NV) X(node_level, NV) X(edge_owner, NE) X(robber, 1) X(setup_i, 1) X(phase, 1)          \
  X(cur, 1) X(decision, 1) X(turn, 1) X(dev_played, 1) X(rolled, 1) X(free_roads, 1) X(ret, 1) X(last_settle, 1)   \
  X(lr, 1) X(la, 1) X(winner, 1) X(last_roll, 1) X(offers, 1) X(offer_n, 1) X(offer_g, 1) X(offer_t, 1)

struct G {
#define DECL(name, k) int32_t name[k];
  FIELDS(DECL)
#undef DECL
  std::mt19937_64 rng;

  int& H(int q, int r) { return hand[q * 5 + r]; }
  int sum5(const int32_t* a) const { return a[0] + a[1] + a[2] + a[3] + a[4]; }
  int randint(int k) { return (int)(rng() % (uint64_t)k); }

  int public_vp(int p) const {
    int v = 0;
    for (int x = 0; x < NV; x++)
      if (node_owner[x] == p) v += node_level[x];
    return v + 2 * (lr[0] == p) + 2 * (la[0] == p);
  }
  int total_vp(int p) const { return public_vp(p) + dev[p * 5 + VPCARD]; }

  void ratios(int p, int* r) const {
    for (int i = 0; i < 5; i++) r[i] = 4;
    for (int v = 0; v < NV; v++)
      if (node_owner[v] == p && vport[v] != -1) {
        if (vport[v] == 5)
          for (int i = 0; i < 5; i++) r[i] = std::min(r[i], 3);
        else
          r[vport[v]] = 2;
      }
  }
  bool free_node(int v) const {
    if (node_owner[v] != -1) return false;
    for (int k = 0; k < VNBN[v]; k++)
      if (node_owner[VNB[v][k]] != -1) return false;
    return true;
  }
  bool settle_ok(int p, int v, bool setup) const {
    if (!free_node(v)) return false;
    if (setup) return true;
    for (int k = 0; k < VEDGEN[v]; k++)
      if (edge_owner[VEDGE[v][k]] == p) return true;
    return false;
  }
  bool road_ok(int p, int e) const {
    if (edge_owner[e] != -1) return false;
    for (int s = 0; s < 2; s++) {
      int v = EDGEV[e][s], o = node_owner[v];
      if (o == p) return true;
      if (o == -1)
        for (int k = 0; k < VEDGEN[v]; k++) {
          int f = VEDGE[v][k];
          if (f != e && edge_owner[f] == p) return true;
        }
    }
    return false;
  }
  bool any_road(int p) const {
    for (int e = 0; e < NE; e++)
      if (road_ok(p, e)) return true;
    return false;
  }
  bool afford(int p, const int* c) const {
    for (int r = 0; r < 5; r++)
      if (hand[p * 5 + r] < c[r]) return false;
    return true;
  }
  int victims(int* out) const {
    int p = cur[0], k = 0;
    bool seen[MAXP] = {};
    for (int s = 0; s < 6; s++) {
      int o = node_owner[HEXV[robber[0]][s]];
      if (o != -1 && o != p && !seen[o] && sum5(hand + o * 5) > 0) seen[o] = true;
    }
    for (int q = 0; q < n[0]; q++)
      if (seen[q]) out[k++] = q;
    return k;
  }
  void dev_moves(uint8_t* m) const {
    int p = cur[0];
    if (dev_played[0]) return;
    bool ok[5];
    for (int c = 0; c < 5; c++) ok[c] = dev[p * 5 + c] - dev_new[p * 5 + c] > 0;
    if (ok[KNIGHT]) m[A_KNIGHT] = 1;
    if (ok[ROADB] && left[p * 3] > 0 && any_road(p)) m[A_ROADB] = 1;
    if (ok[YOP])
      for (int i = 0; i < 15; i++) {
        int a = YOP_A[i], b = YOP_B[i];
        if (bank[a] >= 1 + (a == b) && bank[b] >= 1) m[A_YOP + i] = 1;
      }
    if (ok[MONO])
      for (int r = 0; r < 5; r++) m[A_MONO + r] = 1;
  }
  int legal(uint8_t* m) const {
    std::memset(m, 0, NA);
    int ph = phase[0], p = cur[0];
    switch (ph) {
      case OVER: break;
      case SETUP_SETTLE:
        for (int v = 0; v < NV; v++)
          if (free_node(v)) m[A_SETTLE + v] = 1;
        break;
      case SETUP_ROAD:
        for (int k = 0; k < VEDGEN[last_settle[0]]; k++) {
          int e = VEDGE[last_settle[0]][k];
          if (edge_owner[e] == -1) m[A_ROAD + e] = 1;
        }
        break;
      case PRE_ROLL:
        m[A_ROLL] = 1;
        dev_moves(m);
        break;
      case DISCARD:
        for (int r = 0; r < 5; r++)
          if (hand[decision[0] * 5 + r] > 0) m[A_DISCARD + r] = 1;
        break;
      case ROBBER: {
        int k = 0;
        for (int h = 0; h < NH; h++) {
          if (h == robber[0]) continue;
          bool blocked = false;
          if (friendly[0])
            for (int s = 0; s < 6 && !blocked; s++) {
              int o = node_owner[HEXV[h][s]];
              blocked = o != -1 && o != p && public_vp(o) <= friendly_max[0];
            }
          if (!blocked) m[A_ROBBER + h] = 1, k++;
        }
        if (!k)
          for (int h = 0; h < NH; h++)
            if (h != robber[0]) m[A_ROBBER + h] = 1;
        break;
      }
      case STEAL: {
        int vs[MAXP], k = victims(vs);
        for (int i = 0; i < k; i++) m[A_STEAL + vs[i]] = 1;
        break;
      }
      case FREE_ROAD:
        for (int e = 0; e < NE; e++)
          if (road_ok(p, e)) m[A_ROAD + e] = 1;
        break;
      case RESPOND:
        if (hand[decision[0] * 5 + offer_t[0]] >= 1) m[A_ACCEPT] = 1;
        m[A_DECLINE] = 1;
        break;
      case CONFIRM:
        for (int q = 0; q < n[0]; q++)
          if (answers[q] == 1) m[A_CONFIRM + q] = 1;
        m[A_CANCEL] = 1;
        break;
      default: {  // MAIN
        const int32_t* lf = left + p * 3;
        if (lf[0] && afford(p, ROAD_C))
          for (int e = 0; e < NE; e++)
            if (road_ok(p, e)) m[A_ROAD + e] = 1;
        if (lf[1] && afford(p, SETTLE_C))
          for (int v = 0; v < NV; v++)
            if (settle_ok(p, v, false)) m[A_SETTLE + v] = 1;
        if (lf[2] && afford(p, CITY_C))
          for (int v = 0; v < NV; v++)
            if (node_owner[v] == p && node_level[v] == 1) m[A_CITY + v] = 1;
        if (deck_n[0] && afford(p, DEV_C)) m[A_BUY] = 1;
        dev_moves(m);
        int rt[5];
        ratios(p, rt);
        for (int i = 0; i < 20; i++)
          if (hand[p * 5 + BANK_G[i]] >= rt[BANK_G[i]] && bank[BANK_T[i]] > 0) m[A_BANK + i] = 1;
        if (offers[0] < max_offers[0])
          for (int i = 0; i < 40; i++)
            if (hand[p * 5 + OFF_G[i]] >= OFF_N[i]) m[A_OFFER + i] = 1;
        m[A_END] = 1;
      }
    }
    int c = 0;
    for (int a = 0; a < NA; a++) c += m[a];
    return c;
  }

  // ---- moves ----
  void pay(int p, const int* c) {
    for (int r = 0; r < 5; r++) H(p, r) -= c[r], bank[r] += c[r];
  }
  void place(int p, int v) {
    node_owner[v] = p, node_level[v] = 1;
    left[p * 3 + 1]--;
  }
  int longest(int p) const {
    int best = 0;
    bool seen[NE] = {};
    struct R {
      const G* g;
      int p, *best;
      bool* seen;
      void dfs(int v, int k) {
        if (k > *best) *best = k;
        int o = g->node_owner[v];
        if (k && o != -1 && o != p) return;
        for (int i = 0; i < VEDGEN[v]; i++) {
          int e = VEDGE[v][i];
          if (g->edge_owner[e] == p && !seen[e]) {
            seen[e] = true;
            dfs(EDGEV[e][0] == v ? EDGEV[e][1] : EDGEV[e][0], k + 1);
            seen[e] = false;
          }
        }
      }
    } r{this, p, &best, seen};
    bool start[NV] = {};
    for (int e = 0; e < NE; e++)
      if (edge_owner[e] == p) start[EDGEV[e][0]] = start[EDGEV[e][1]] = true;
    for (int v = 0; v < NV; v++)
      if (start[v]) r.dfs(v, 0);
    return best;
  }
  void update_road() {
    int top = 0;
    for (int q = 0; q < n[0]; q++) road_len[q] = longest(q), top = std::max(top, (int)road_len[q]);
    if (top < 5) {
      lr[0] = -1;
    } else if (lr[0] == -1 || road_len[lr[0]] < top) {
      int lead = -1, cnt = 0;
      for (int q = 0; q < n[0]; q++)
        if (road_len[q] == top) lead = q, cnt++;
      lr[0] = cnt == 1 ? lead : -1;
    }
  }
  void update_army() {
    int p = cur[0], k = played[p * 5 + KNIGHT];
    if (k >= 3 && (la[0] == -1 || k > played[la[0] * 5 + KNIGHT])) la[0] = p;
  }
  int roll_dice() {
    if (balanced[0]) {
      if (dice_n[0] <= 5) {
        int k = 0;
        for (int a = 1; a <= 6; a++)
          for (int b = 1; b <= 6; b++) dice[k++] = a + b;
        dice_n[0] = 36;
        for (int i = 35; i > 0; i--) std::swap(dice[i], dice[randint(i + 1)]);
      }
      int d = dice[--dice_n[0]];
      dice[dice_n[0]] = 0;
      return d;
    }
    return 2 + randint(6) + randint(6);
  }
  void produce(int d) {
    int owed[MAXP][5] = {};
    for (int h = 0; h < NH; h++) {
      if (hex_num[h] != d || h == robber[0]) continue;
      int r = hex_res[h];
      for (int s = 0; s < 6; s++) {
        int o = node_owner[HEXV[h][s]];
        if (o != -1) owed[o][r] += node_level[HEXV[h][s]];
      }
    }
    for (int r = 0; r < 5; r++) {
      int tot = 0, cnt = 0, one = -1;
      for (int q = 0; q < n[0]; q++)
        if (owed[q][r]) tot += owed[q][r], cnt++, one = q;
      if (!tot) continue;
      if (tot <= bank[r]) {
        for (int q = 0; q < n[0]; q++) H(q, r) += owed[q][r];
        bank[r] -= tot;
      } else if (cnt == 1) {
        H(one, r) += bank[r];
        bank[r] = 0;
      }
    }
  }
  void after_discards() {
    int best = -1, bd = 99;
    for (int q = 0; q < n[0]; q++)
      if (discard_left[q] > 0) {
        int d = (q - cur[0] + n[0]) % n[0];
        if (d < bd) bd = d, best = q;
      }
    if (best >= 0)
      phase[0] = DISCARD, decision[0] = best;
    else
      phase[0] = ROBBER, decision[0] = cur[0];
  }
  void steal(int victim) {
    int pick = randint(sum5(hand + victim * 5)), r = 0;
    for (r = 0; r < 5; r++) {
      if (pick < H(victim, r)) break;
      pick -= H(victim, r);
    }
    H(victim, r)--;
    H(cur[0], r)++;
  }
  void check_win() {
    int ph = phase[0];
    if (ph == SETUP_SETTLE || ph == SETUP_ROAD || ph == OVER) return;
    if (total_vp(cur[0]) >= vp_to_win[0]) winner[0] = cur[0], phase[0] = OVER;
  }
  void apply(int a) {
    int p = cur[0], ph = phase[0], N = n[0];
    if (a < A_ROAD) {  // settle
      int v = a - A_SETTLE;
      if (ph == SETUP_SETTLE) {
        place(p, v);
        last_settle[0] = v;
        if (setup_i[0] >= N)
          for (int k = 0; k < VHEXN[v]; k++) {
            int r = hex_res[VHEX[v][k]];
            if (r >= 0 && bank[r] > 0) H(p, r)++, bank[r]--;
          }
        phase[0] = SETUP_ROAD;
      } else {
        pay(p, SETTLE_C);
        place(p, v);
        update_road();
      }
    } else if (a < A_CITY) {  // road
      int e = a - A_ROAD;
      if (ph != SETUP_ROAD && ph != FREE_ROAD) pay(p, ROAD_C);
      edge_owner[e] = p;
      left[p * 3]--;
      update_road();
      if (ph == SETUP_ROAD) {
        setup_i[0]++;
        if (setup_i[0] >= 2 * N) {
          cur[0] = 0, turn[0] = 1, phase[0] = PRE_ROLL;
        } else {
          int i = setup_i[0];
          cur[0] = i < N ? i : 2 * N - 1 - i;
          phase[0] = SETUP_SETTLE;
        }
      } else if (ph == FREE_ROAD) {
        free_roads[0]--;
        if (free_roads[0] <= 0 || !left[p * 3] || !any_road(p)) phase[0] = ret[0];
      }
    } else if (a < A_BUY) {
      int v = a - A_CITY;
      pay(p, CITY_C);
      node_level[v] = 2;
      left[p * 3 + 1]++, left[p * 3 + 2]--;
    } else if (a == A_BUY) {
      pay(p, DEV_C);
      int c = deck[--deck_n[0]];
      deck[deck_n[0]] = 0;
      dev[p * 5 + c]++, dev_new[p * 5 + c]++;
    } else if (a < A_ROLL) {  // dev plays
      int c = a == A_KNIGHT ? KNIGHT : a == A_ROADB ? ROADB : a < A_MONO ? YOP : MONO;
      dev[p * 5 + c]--, played[p * 5 + c]++;
      dev_played[0] = 1;
      if (c == KNIGHT) {
        update_army();
        ret[0] = ph, phase[0] = ROBBER;
      } else if (c == ROADB) {
        free_roads[0] = std::min(2, (int)left[p * 3]);
        ret[0] = ph, phase[0] = FREE_ROAD;
      } else if (c == YOP) {
        int i = a - A_YOP;
        H(p, YOP_A[i])++, bank[YOP_A[i]]--;
        H(p, YOP_B[i])++, bank[YOP_B[i]]--;
      } else {
        int r = a - A_MONO, got = 0;
        for (int q = 0; q < N; q++)
          if (q != p) got += H(q, r), H(q, r) = 0;
        H(p, r) += got;
      }
    } else if (a == A_ROLL) {
      int d = roll_dice();
      last_roll[0] = d, rolled[0] = 1;
      if (d == 7) {
        for (int q = 0; q < N; q++) {
          int c = sum5(hand + q * 5);
          discard_left[q] = c > discard_limit[0] ? c / 2 : 0;
        }
        ret[0] = MAIN;
        after_discards();
      } else {
        produce(d);
        phase[0] = MAIN;
      }
    } else if (a == A_END) {
      for (int c = 0; c < 5; c++) dev_new[p * 5 + c] = 0;
      cur[0] = (p + 1) % N;
      turn[0]++;
      dev_played[0] = rolled[0] = 0;
      offers[0] = 0;
      phase[0] = PRE_ROLL;
      if (turn[0] > max_turns[0]) phase[0] = OVER;
    } else if (a < A_ROBBER) {  // discard
      int d = decision[0], r = a - A_DISCARD;
      H(d, r)--, bank[r]++;
      discard_left[d]--;
      after_discards();
      check_win();
      return;
    } else if (a < A_STEAL) {
      robber[0] = a - A_ROBBER;
      int vs[MAXP], k = victims(vs);
      if (k > 1) {
        phase[0] = STEAL;
      } else {
        if (k) steal(vs[0]);
        phase[0] = ret[0];
      }
    } else if (a < A_BANK) {
      steal(a - A_STEAL);
      phase[0] = ret[0];
    } else if (a < A_OFFER) {
      int i = a - A_BANK, g = BANK_G[i], t = BANK_T[i], rt[5];
      ratios(p, rt);
      H(p, g) -= rt[g], bank[g] += rt[g];
      H(p, t)++, bank[t]--;
    } else if (a < A_ACCEPT) {
      int i = a - A_OFFER;
      offer_n[0] = OFF_N[i], offer_g[0] = OFF_G[i], offer_t[0] = OFF_T[i];
      offers[0]++;
      for (int q = 0; q < MAXP; q++) answers[q] = -1;
      phase[0] = RESPOND;
      decision[0] = (p + 1) % N;
      return;
    } else if (a == A_ACCEPT || a == A_DECLINE) {
      answers[decision[0]] = a == A_ACCEPT;
      int nxt = (decision[0] + 1) % N;
      if (nxt != p) {
        decision[0] = nxt;
        return;
      }
      decision[0] = p;
      bool any = false;
      for (int q = 0; q < N; q++) any |= answers[q] == 1;
      phase[0] = any ? CONFIRM : MAIN;
      if (!any) offer_n[0] = offer_g[0] = offer_t[0] = 0;
      return;
    } else if (a < A_CANCEL) {
      int q = a - A_CONFIRM, k = offer_n[0], g = offer_g[0], t = offer_t[0];
      H(p, g) -= k, H(q, g) += k, H(q, t)--, H(p, t)++;
      offer_n[0] = offer_g[0] = offer_t[0] = 0, phase[0] = MAIN;
    } else {  // cancel
      offer_n[0] = offer_g[0] = offer_t[0] = 0, phase[0] = MAIN;
    }
    if (phase[0] != DISCARD) decision[0] = cur[0];
    check_win();
  }

  void result(float* out) const {
    if (winner[0] >= 0) {
      for (int q = 0; q < n[0]; q++) out[q] = q == winner[0];
      return;
    }
    int vp[MAXP], top = 0, cnt = 0;
    for (int q = 0; q < n[0]; q++) vp[q] = total_vp(q), top = std::max(top, vp[q]);
    for (int q = 0; q < n[0]; q++) cnt += vp[q] == top;
    for (int q = 0; q < n[0]; q++) out[q] = vp[q] == top ? 1.0f / cnt : 0.0f;
  }

  // other seats' dev cards dealt again from the deck and their cards (what ``seat`` can't see)
  void determinize(int seat, std::mt19937_64& r) {
    std::vector<int> pool(deck, deck + deck_n[0]);
    for (int q = 0; q < n[0]; q++)
      if (q != seat)
        for (int c = 0; c < 5; c++)
          for (int k = 0; k < dev[q * 5 + c]; k++) pool.push_back(c);
    for (int i = (int)pool.size() - 1; i > 0; i--) std::swap(pool[i], pool[r() % (uint64_t)(i + 1)]);
    for (int q = 0; q < n[0]; q++) {
      if (q == seat) continue;
      int old = sum5(dev + q * 5) - sum5(dev_new + q * 5), nw = sum5(dev_new + q * 5);
      for (int c = 0; c < 5; c++) dev[q * 5 + c] = dev_new[q * 5 + c] = 0;
      for (int k = 0; k < old; k++) dev[q * 5 + pool.back()]++, pool.pop_back();
      for (int k = 0; k < nw; k++) {
        int c = pool.back();
        pool.pop_back();
        dev[q * 5 + c]++, dev_new[q * 5 + c]++;
      }
    }
    deck_n[0] = (int)pool.size();
    for (int i = 0; i < 25; i++) deck[i] = i < deck_n[0] ? pool[i] : 0;
    rng.seed(r());
  }

  // ---- features (features.py) ----
  void observe(int me, float* out) const {
    constexpr int FN = 19, FE = 4, FT = 8;
    int N = n[0];
    auto rel = [&](int q) { return ((q - me) % N + N) % N; };
    std::memset(out, 0, sizeof(float) * OBS);
    float* node = out;
    for (int v = 0; v < NV; v++) {
      float* f = node + v * FN;
      if (node_owner[v] >= 0) f[2 * rel(node_owner[v]) + node_level[v] - 1] = 1;
      if (vport[v] != -1) f[8 + (vport[v] == 5 ? 5 : vport[v])] = 1;
      for (int k = 0; k < VHEXN[v]; k++) {
        int h = VHEX[v][k];
        if (hex_res[h] >= 0 && h != robber[0]) f[14 + hex_res[h]] = (float)((double)f[14 + hex_res[h]] + pips(hex_num[h]) / 5.0);
      }
    }
    float* edge = node + NV * FN;
    for (int e = 0; e < NE; e++)
      if (edge_owner[e] >= 0) edge[e * FE + rel(edge_owner[e])] = 1;
    float* tile = edge + NE * FE;
    for (int h = 0; h < NH; h++) {
      tile[h * FT + (hex_res[h] < 0 ? 5 : hex_res[h])] = 1;
      tile[h * FT + 6] = (float)(pips(hex_num[h]) / 5.0);
      tile[h * FT + 7] = h == robber[0];
    }
    float* g = tile + NH * FT;
    int k = 0;
    for (int s = 0; s < 4; s++) {
      if (s >= N) {
        k += 12;
        continue;
      }
      int q = (me + s) % N;
      double row[12] = {public_vp(q) / 10.0, sum5(hand + q * 5) / 10.0, sum5(dev + q * 5) / 5.0,
                        played[q * 5 + KNIGHT] / 5.0, road_len[q] / 15.0, (double)(lr[0] == q), (double)(la[0] == q),
                        left[q * 3] / 15.0, left[q * 3 + 1] / 5.0, left[q * 3 + 2] / 4.0, discard_left[q] / 5.0, 1.0};
      for (double x : row) g[k++] = (float)x;
    }
    for (int r = 0; r < 5; r++) g[k++] = (float)(hand[me * 5 + r] / 5.0);
    for (int r = 0; r < 5; r++) g[k++] = (float)(dev[me * 5 + r] / 3.0);
    for (int r = 0; r < 5; r++) g[k++] = (float)(dev_new[me * 5 + r] / 3.0);
    for (int r = 0; r < 5; r++) g[k++] = (float)(bank[r] / 19.0);
    g[k++] = (float)(deck_n[0] / 25.0);
    g[k + phase[0]] = 1;
    k += NPHASE;
    double tail[6] = {(double)(decision[0] == me), (double)(cur[0] == me), (double)dev_played[0], free_roads[0] / 2.0,
                      offers[0] / 2.0, turn[0] / 200.0};
    for (double x : tail) g[k++] = (float)x;
    if (offer_n[0]) g[k + offer_g[0]] = (float)(offer_n[0] / 2.0), g[k + 5 + offer_t[0]] = 1;
    k += 10;
    g[k + rel(cur[0])] = 1;
    k += 4;
    for (int q = 0; q < N; q++)
      if (answers[q] >= 0) g[k + rel(q)] = (float)answers[q];
    k += 4;
    g[k++] = (float)(vp_to_win[0] / 10.0);
  }
  static constexpr int OBS = NV * 19 + NE * 4 + NH * 8 + 105;
};

std::string layout() {
  std::string s;
#define LAY(name, k) s += std::string(#name) + ":" + std::to_string(k) + ",";
  FIELDS(LAY)
#undef LAY
  return s;
}
void pack(const G& g, int32_t* out) {
  int o = 0;
#define PK(name, k) std::memcpy(out + o, g.name, 4 * k), o += k;
  FIELDS(PK)
#undef PK
}
void unpack(G& g, const int32_t* in) {
  int o = 0;
#define UP(name, k) std::memcpy(g.name, in + o, 4 * k), o += k;
  FIELDS(UP)
#undef UP
}
constexpr int state_size() {
  int s = 0;
#define SZ(name, k) s += k;
  FIELDS(SZ)
#undef SZ
  return s;
}

// ---- batched max-n search ----
struct Node {
  float prior[NA];
  int32_t visits[NA];
  float w[NA][MAXP];
  int32_t kid[NA];
  bool expanded;
};

struct Slot {
  G root, sim;
  std::vector<Node> nodes;
  std::vector<std::pair<int, int>> path;  // (node, action)
  int leaf = -1, sims = 0, done_sims = 0, seat = 0;
  bool waiting = false;
  std::mt19937_64 rng;
};

struct Pool {
  std::vector<Slot> slots;
  float c_puct = 1.5f;
};

int new_node(Slot& s) {
  s.nodes.emplace_back();
  Node& n = s.nodes.back();
  std::memset(&n, 0, sizeof(Node));
  for (int a = 0; a < NA; a++) n.kid[a] = -1;
  return (int)s.nodes.size() - 1;
}

void backup(Slot& s, const float* v) {
  for (auto [ni, a] : s.path) {
    Node& n = s.nodes[ni];
    n.visits[a]++;
    for (int q = 0; q < MAXP; q++) n.w[a][q] += v[q];
  }
  s.path.clear();
  s.done_sims++;
}

// walk one simulation down from the root; true if it stopped at a leaf that needs the net
bool descend(Pool& P, Slot& s) {
  s.sim = s.root;
  s.sim.determinize(s.seat, s.rng);
  int ni = 0;
  uint8_t m[NA];
  for (int depth = 0; depth < 400; depth++) {
    G& g = s.sim;
    if (g.phase[0] == OVER) {
      float v[MAXP] = {};
      g.result(v);
      backup(s, v);
      return false;
    }
    Node& n = s.nodes[ni];
    if (!n.expanded) {
      s.leaf = ni;
      return true;
    }
    g.legal(m);
    int dec = g.decision[0], N = g.n[0], tot = 0;
    for (int a = 0; a < NA; a++)
      if (m[a]) tot += n.visits[a];
    float sq = std::sqrt(1.0f + tot), best_s = -1e30f;
    int best = -1;
    for (int a = 0; a < NA; a++) {
      if (!m[a]) continue;
      int na = n.visits[a];
      float q = na ? n.w[a][dec] / na : 1.0f / N;
      float sc = q + P.c_puct * n.prior[a] * sq / (1 + na);
      if (sc > best_s) best_s = sc, best = a;
    }
    s.path.push_back({ni, best});
    g.apply(best);
    int k = s.nodes[ni].kid[best];
    if (k < 0) {
      k = new_node(s);
      s.nodes[ni].kid[best] = k;
    }
    ni = k;
  }
  float v[MAXP] = {};
  s.sim.result(v);
  backup(s, v);
  return false;
}
}  // namespace

// ---- API ----
API void four_init(const int32_t* hexv, const int32_t* edgev, const int32_t* vhex, const int32_t* vedge,
                   const int32_t* vnb, const int32_t* tables) {
  for (int h = 0; h < NH; h++)
    for (int s = 0; s < 6; s++) HEXV[h][s] = hexv[h * 6 + s];
  for (int e = 0; e < NE; e++) EDGEV[e][0] = edgev[2 * e], EDGEV[e][1] = edgev[2 * e + 1];
  for (int v = 0; v < NV; v++) {
    VHEXN[v] = VEDGEN[v] = VNBN[v] = 0;
    for (int k = 0; k < 3; k++) {
      if (vhex[v * 3 + k] >= 0) VHEX[v][VHEXN[v]++] = vhex[v * 3 + k];
      if (vedge[v * 3 + k] >= 0) VEDGE[v][VEDGEN[v]++] = vedge[v * 3 + k];
      if (vnb[v * 3 + k] >= 0) VNB[v][VNBN[v]++] = vnb[v * 3 + k];
    }
  }
  int o = 0;
  for (int i = 0; i < 15; i++) YOP_A[i] = tables[o++], YOP_B[i] = tables[o++];
  for (int i = 0; i < 40; i++) OFF_N[i] = tables[o++], OFF_G[i] = tables[o++], OFF_T[i] = tables[o++];
  for (int i = 0; i < 20; i++) BANK_G[i] = tables[o++], BANK_T[i] = tables[o++];
  topo_ready = true;
}
API const char* four_layout() {
  static std::string s = layout();
  return s.c_str();
}
API int four_state_size() { return state_size(); }
API int four_obs_dim() { return G::OBS; }

// single positions, for the oracle tests and the advisor
API int four_legal(const int32_t* st, uint8_t* mask) {
  G g;
  unpack(g, st);
  return g.legal(mask);
}
API void four_apply(int32_t* st, int a, uint64_t seed) {
  G g;
  unpack(g, st);
  g.rng.seed(seed);
  g.apply(a);
  pack(g, st);
}
API void four_observe(const int32_t* st, int me, float* out) {
  G g;
  unpack(g, st);
  g.observe(me, out);
}
API int four_longest(const int32_t* st, int p) {
  G g;
  unpack(g, st);
  return g.longest(p);
}

// batches of games: env i is a state row the caller keeps; these step many at once
API void four_set_threads(int n) { n_threads = std::max(1, n); }
API void four_env_apply(int32_t* st, int n, const int32_t* acts, const uint64_t* seeds) {
  parallel(n, [&](int i) { four_apply(st + (size_t)i * state_size(), acts[i], seeds[i]); });
}
API void four_env_info(const int32_t* st, int n, uint8_t* masks, float* obs, int32_t* info, float* result) {
  // info per env: decision, phase, winner, turn, legal count
  parallel(n, [&](int i) {
    G g;
    unpack(g, st + (size_t)i * state_size());
    info[i * 5 + 3] = g.turn[0];
    info[i * 5 + 4] = g.legal(masks + (size_t)i * NA);
    info[i * 5] = g.decision[0], info[i * 5 + 1] = g.phase[0], info[i * 5 + 2] = g.winner[0];
    if (obs) g.observe(g.decision[0], obs + (size_t)i * G::OBS);
    float r[MAXP] = {};
    g.result(r);
    std::memcpy(result + i * MAXP, r, sizeof r);
  });
}

API void* four_pool_new(int n, float c_puct) {
  Pool* p = new Pool;
  p->slots.resize(n);
  p->c_puct = c_puct;
  return p;
}
API void four_pool_free(void* p) { delete (Pool*)p; }
// start a search in slot i from state ``st`` (from the mover's view)
API void four_pool_root(void* pp, int i, const int32_t* st, int sims, uint64_t seed) {
  Pool& P = *(Pool*)pp;
  Slot& s = P.slots[i];
  unpack(s.root, st);
  s.root.rng.seed(seed);
  s.rng.seed(seed ^ 0x9e3779b97f4a7c15ULL);
  s.seat = s.root.decision[0];
  s.nodes.clear();
  s.nodes.reserve(sims + 2);
  new_node(s);
  s.path.clear();
  s.sims = sims, s.done_sims = 0, s.waiting = false, s.leaf = -1;
}
// every slot walks until it needs the net (writes its leaf's features and mask) or runs out of simulations;
// returns how many leaves wait (``need[i]`` = 1 for those)
API int four_pool_select(void* pp, float* obs, uint8_t* masks, uint8_t* need) {
  Pool& P = *(Pool*)pp;
  parallel((int)P.slots.size(), [&](int i) {
    Slot& s = P.slots[i];
    need[i] = 0;
    if (s.sims == 0) return;
    while (s.done_sims < s.sims) {
      if (descend(P, s)) {
        s.sim.observe(s.sim.decision[0], obs + (size_t)i * G::OBS);
        s.sim.legal(masks + (size_t)i * NA);
        need[i] = 1;
        break;
      }
    }
  });
  int k = 0;
  for (size_t i = 0; i < P.slots.size(); i++) k += need[i];
  return k;
}
// the net's answer for each waiting leaf: priors over moves and win chances with the leaf's mover first
API void four_pool_backup(void* pp, const float* priors, const float* values, const uint8_t* need) {
  Pool& P = *(Pool*)pp;
  parallel((int)P.slots.size(), [&](int i) {
    if (!need[i]) return;
    Slot& s = P.slots[i];
    Node& n = s.nodes[s.leaf];
    std::memcpy(n.prior, priors + i * NA, sizeof(float) * NA);
    n.expanded = true;
    int N = s.sim.n[0], me = s.sim.decision[0];
    float v[MAXP] = {};
    for (int q = 0; q < N; q++) v[q] = values[i * MAXP + ((q - me) % N + N) % N];
    backup(s, v);
  });
}
// visit counts and the mover's average win chance per root move
API void four_pool_result(void* pp, int i, int32_t* visits, float* q, float* value) {
  Slot& s = ((Pool*)pp)->slots[i];
  Node& n = s.nodes[0];
  int dec = s.root.decision[0], tot = 0;
  float v[MAXP] = {};
  for (int a = 0; a < NA; a++) {
    visits[a] = n.visits[a];
    q[a] = n.visits[a] ? n.w[a][dec] / n.visits[a] : NAN;
    tot += n.visits[a];
    for (int p = 0; p < MAXP; p++) v[p] += n.w[a][p];
  }
  for (int p = 0; p < MAXP; p++) value[p] = tot ? v[p] / tot : 0;
  s.sims = 0;
}
