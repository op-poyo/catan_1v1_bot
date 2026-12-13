/* Headless C port of the 1v1 Catan engine and HeuristicBot, for fast mass simulation.
 *
 * Mirrors catan1v1/game.py and catan1v1/bots/heuristic.py decision for decision
 * (tests/test_fast.py checks this). Only randomness differs: dice, decks, steals
 * and boards use a xoshiro-style RNG instead of Python's Mersenne Twister.
 * Topology and rules are passed in from Python by cf_init().
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NH 19
#define NV 54
#define NE 72
#define NPARAMS 27
#define ACTION_INTS 13

enum { SETUP_SETTLEMENT, SETUP_ROAD, PRE_ROLL, DISCARD, MOVE_ROBBER, MAIN, ROAD_BUILDING, DECIDE_TRADE, GAME_OVER };
enum { A_SETTLE, A_ROAD, A_CITY, A_BUY_DEV, A_KNIGHT, A_RB, A_YOP, A_MONO, A_ROLL, A_DISCARD, A_ROBBER, A_BANK,
       A_PROPOSE, A_ACCEPT, A_REJECT, A_END };
enum { KNIGHT, VPCARD, ROADB, YOP, MONO };
enum { O_SETTLE, O_CITY, O_ROAD, O_DEV };
#define DESERT (-1)
#define GENERIC_PORT 5

static int HV[NH][6], VH[NV][3], VHn[NV], VN[NV][3], VNn[NV], VE[NV][3], VEn[NV], EV[NE][2], HN[NH][6], HNn[NH];
static int PORT_SLOTS[9], DIST[NV][NV];
static struct {
    int vp_to_win, discard_limit, balanced_dice, reshuffle_at, friendly_robber, friendly_max_vp, player_trades,
        max_props, separate_red, bank_size, dev_deck[5], max_settlements, max_cities, max_roads, lr_min, la_min,
        max_turns;
} R;

static const int ROAD_COST[5] = {1, 1, 0, 0, 0}, SETTLE_COST[5] = {1, 1, 1, 1, 0}, CITY_COST[5] = {0, 0, 0, 2, 3},
                 DEV_COST[5] = {0, 0, 1, 1, 1}, ZERO_COST[5] = {0, 0, 0, 0, 0};
static const int HEX_RESOURCE_COUNTS[5] = {4, 3, 4, 4, 3};
static const int NUMBER_TOKENS[18] = {2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12};
static const int PORT_TYPES[9] = {0, 1, 2, 3, 4, 5, 5, 5, 5};
static const int SETUP_ORDER[4] = {0, 1, 1, 0};

typedef struct {
    int hand[5], dev[5], dev_new[5], knights, roads_left, settlements_left, cities_left, road_length;
} Player;

typedef struct {
    int hex_res[NH], hex_num[NH], port_edge[9], port_type[9];
    int vertex_port[NV], vertex_pips[NV][5];
    Player pl[2];
    int bank[5], vo[NV], vl[NV], eo[NE], robber;
    int dev_deck[64], ndev, dice[36][2], ndice;
    int phase, setup_index, current, turn, dev_played, trades_proposed;
    int has_pending, pgive[5], pget[5];
    int free_roads, return_phase, discard_pending[2];
    int lr_holder, la_holder, winner, last_setup_vertex;
    uint64_t rng;
} State;

typedef struct {
    int kind, a, b, give[5], get[5];
} Action;

typedef struct {
    double res[5], new_bonus, generic_port, specific_port, port_scarcity, settle_prio, city_prio, road_prio, dev_prio, spot_scale,
        missing_pen, road_decay, robber_self, hand_card, overflow_pen, steal_bonus, mono_min, extra_road,
        knight_eager, pair_planning, accept_margin, max_props, allow_trades;
} Params;

typedef struct {
    double prio;
    int name;
    const int *cost;
    int arg;
} Option;

/* ------------------------------------------------------------------ rng */
static uint64_t next_u64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static int rand_below(uint64_t *s, int n) { return (int)(((unsigned __int128)next_u64(s) * (unsigned)n) >> 64); }
static void shuffle(int *a, int n, uint64_t *s) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand_below(s, i + 1), t = a[i];
        a[i] = a[j];
        a[j] = t;
    }
}

/* -------------------------------------------------------------- helpers */
static int pips(int n) { return (n == 0 || n == 7) ? 0 : 6 - abs(7 - n); }
static int can_afford(const int *h, const int *c) {
    for (int r = 0; r < 5; r++)
        if (h[r] < c[r]) return 0;
    return 1;
}
static int missing_cards(const int *h, const int *c) {
    int m = 0;
    for (int r = 0; r < 5; r++)
        if (c[r] > h[r]) m += c[r] - h[r];
    return m;
}
static int hand_sum(const int *h) { return h[0] + h[1] + h[2] + h[3] + h[4]; }

static void derive_board(State *s) {
    for (int v = 0; v < NV; v++) {
        s->vertex_port[v] = -1;
        for (int r = 0; r < 5; r++) s->vertex_pips[v][r] = 0;
    }
    for (int i = 0; i < 9; i++)
        for (int k = 0; k < 2; k++) s->vertex_port[EV[s->port_edge[i]][k]] = s->port_type[i];
    for (int v = 0; v < NV; v++)
        for (int k = 0; k < VHn[v]; k++) {
            int h = VH[v][k];
            if (s->hex_res[h] != DESERT) s->vertex_pips[v][s->hex_res[h]] += pips(s->hex_num[h]);
        }
}

static int visible_vp(const State *s, int p) {
    const Player *pl = &s->pl[p];
    int vp = (R.max_settlements - pl->settlements_left) + 2 * (R.max_cities - pl->cities_left);
    if (s->lr_holder == p) vp += 2;
    if (s->la_holder == p) vp += 2;
    return vp;
}
static int victory_points(const State *s, int p) { return visible_vp(s, p) + s->pl[p].dev[VPCARD]; }

static void trade_ratios(const State *s, int p, int *ratios) {
    for (int r = 0; r < 5; r++) ratios[r] = 4;
    for (int i = 0; i < 9; i++)
        for (int k = 0; k < 2; k++)
            if (s->vo[EV[s->port_edge[i]][k]] == p) {
                if (s->port_type[i] == GENERIC_PORT) {
                    for (int r = 0; r < 5; r++)
                        if (ratios[r] > 3) ratios[r] = 3;
                } else
                    ratios[s->port_type[i]] = 2;
            }
}

static int vertex_free(const State *s, int v) {
    if (s->vo[v] != -1) return 0;
    for (int k = 0; k < VNn[v]; k++)
        if (s->vo[VN[v][k]] != -1) return 0;
    return 1;
}

static int settlement_spots(const State *s, int p, int setup, int *out) {
    int n = 0;
    if (setup) {
        for (int v = 0; v < NV; v++)
            if (vertex_free(s, v)) out[n++] = v;
        return n;
    }
    char near[NV] = {0};
    for (int e = 0; e < NE; e++)
        if (s->eo[e] == p) near[EV[e][0]] = near[EV[e][1]] = 1;
    for (int v = 0; v < NV; v++)
        if (near[v] && vertex_free(s, v)) out[n++] = v;
    return n;
}

static int road_spots(const State *s, int p, int *out) {
    char hub[NV] = {0}, mark[NE] = {0};
    for (int v = 0; v < NV; v++)
        if (s->vo[v] == p) hub[v] = 1;
    for (int e = 0; e < NE; e++)
        if (s->eo[e] == p)
            for (int k = 0; k < 2; k++)
                if (s->vo[EV[e][k]] == -1) hub[EV[e][k]] = 1;
    for (int v = 0; v < NV; v++)
        if (hub[v])
            for (int k = 0; k < VEn[v]; k++)
                if (s->eo[VE[v][k]] == -1) mark[VE[v][k]] = 1;
    int n = 0;
    for (int e = 0; e < NE; e++)
        if (mark[e]) out[n++] = e;
    return n;
}

static int city_spots(const State *s, int p, int *out) {
    int n = 0;
    for (int v = 0; v < NV; v++)
        if (s->vo[v] == p && s->vl[v] == 1) out[n++] = v;
    return n;
}

static int robber_hexes(const State *s, int *out) {
    int p = s->current, n = 0;
    for (int h = 0; h < NH; h++) {
        if (h == s->robber) continue;
        if (R.friendly_robber) {
            int blocked = 0;
            for (int k = 0; k < 6; k++) {
                int o = s->vo[HV[h][k]];
                if (o != -1 && o != p && visible_vp(s, o) <= R.friendly_max_vp) {
                    blocked = 1;
                    break;
                }
            }
            if (blocked) continue;
        }
        out[n++] = h;
    }
    if (!n)
        for (int h = 0; h < NH; h++)
            if (h != s->robber) out[n++] = h;
    return n;
}

/* ---------------------------------------------------------- longest road */
typedef struct {
    int best;
    char visited[NE];
} RoadSearch;
static void lr_dfs(const State *s, int p, int v, int len, RoadSearch *rs) {
    if (len > rs->best) rs->best = len;
    if (len > 0 && s->vo[v] != -1 && s->vo[v] != p) return;
    for (int k = 0; k < VEn[v]; k++) {
        int e = VE[v][k];
        if (s->eo[e] == p && !rs->visited[e]) {
            rs->visited[e] = 1;
            lr_dfs(s, p, EV[e][0] == v ? EV[e][1] : EV[e][0], len + 1, rs);
            rs->visited[e] = 0;
        }
    }
}
static int longest_road(const State *s, int p) {
    char start[NV] = {0};
    int any = 0;
    for (int e = 0; e < NE; e++)
        if (s->eo[e] == p) start[EV[e][0]] = start[EV[e][1]] = any = 1;
    if (!any) return 0;
    RoadSearch rs;
    memset(&rs, 0, sizeof rs);
    for (int v = 0; v < NV; v++)
        if (start[v]) lr_dfs(s, p, v, 0, &rs);
    return rs.best;
}

static void update_longest_road(State *s) {
    int len[2] = {longest_road(s, 0), longest_road(s, 1)};
    s->pl[0].road_length = len[0];
    s->pl[1].road_length = len[1];
    int best = len[0] > len[1] ? len[0] : len[1];
    int holder = s->lr_holder;
    if (best < R.lr_min)
        s->lr_holder = -1;
    else if (holder != -1 && len[holder] == best) {
    } else
        s->lr_holder = len[0] == len[1] ? -1 : (len[0] > len[1] ? 0 : 1);
}
static void update_largest_army(State *s) {
    int p = s->current, k = s->pl[p].knights, h = s->la_holder;
    if (k >= R.la_min && (h == -1 || k > s->pl[h].knights)) s->la_holder = p;
}

/* ------------------------------------------------------------- new game */
static int reds_separated(const int *num) {
    for (int h = 0; h < NH; h++)
        if (num[h] == 6 || num[h] == 8)
            for (int k = 0; k < HNn[h]; k++) {
                int o = num[HN[h][k]];
                if (o == 6 || o == 8) return 0;
            }
    return 1;
}

static void new_game(State *s, uint64_t seed) {
    memset(s, 0, sizeof *s);
    s->rng = seed * 0x2545F4914F6CDD1DULL + 1;
    int res[NH], n = 0;
    for (int r = 0; r < 5; r++)
        for (int i = 0; i < HEX_RESOURCE_COUNTS[r]; i++) res[n++] = r;
    res[n++] = DESERT;
    shuffle(res, NH, &s->rng);
    int land[NH], nl = 0;
    for (int h = 0; h < NH; h++) {
        s->hex_res[h] = res[h];
        if (res[h] != DESERT) land[nl++] = h;
        else s->robber = h;
    }
    for (int tries = 0; tries < 10000; tries++) {
        int nums[18];
        memcpy(nums, NUMBER_TOKENS, sizeof nums);
        shuffle(nums, 18, &s->rng);
        for (int h = 0; h < NH; h++) s->hex_num[h] = 0;
        for (int i = 0; i < nl; i++) s->hex_num[land[i]] = nums[i];
        if (!R.separate_red || reds_separated(s->hex_num)) break;
    }
    int ports[9];
    memcpy(ports, PORT_TYPES, sizeof ports);
    shuffle(ports, 9, &s->rng);
    for (int i = 0; i < 9; i++) {
        s->port_edge[i] = PORT_SLOTS[i];
        s->port_type[i] = ports[i];
    }
    derive_board(s);
    for (int p = 0; p < 2; p++) {
        s->pl[p].roads_left = R.max_roads;
        s->pl[p].settlements_left = R.max_settlements;
        s->pl[p].cities_left = R.max_cities;
    }
    for (int r = 0; r < 5; r++) s->bank[r] = R.bank_size;
    for (int v = 0; v < NV; v++) s->vo[v] = -1;
    for (int e = 0; e < NE; e++) s->eo[e] = -1;
    s->ndev = 0;
    for (int c = 0; c < 5; c++)
        for (int i = 0; i < R.dev_deck[c]; i++) s->dev_deck[s->ndev++] = c;
    shuffle(s->dev_deck, s->ndev, &s->rng);
    s->phase = SETUP_SETTLEMENT;
    s->return_phase = MAIN;
    s->lr_holder = s->la_holder = s->winner = s->last_setup_vertex = -1;
}

static int decider(const State *s) {
    if (s->phase == DISCARD)
        for (int i = 0; i < 2; i++) {
            int p = (s->current + i) % 2;
            if (s->discard_pending[p] > 0) return p;
        }
    if (s->phase == DECIDE_TRADE) return 1 - s->current;
    return s->current;
}

/* ---------------------------------------------------------------- apply */
static void pay(State *s, Player *pl, const int *c) {
    for (int r = 0; r < 5; r++) {
        pl->hand[r] -= c[r];
        s->bank[r] += c[r];
    }
}

static void produce(State *s, int number) {
    int owed[2][5] = {{0}};
    for (int h = 0; h < NH; h++) {
        if (s->hex_num[h] != number || h == s->robber) continue;
        int r = s->hex_res[h];
        for (int k = 0; k < 6; k++) {
            int o = s->vo[HV[h][k]];
            if (o != -1) owed[o][r] += s->vl[HV[h][k]];
        }
    }
    for (int r = 0; r < 5; r++) {
        int total = owed[0][r] + owed[1][r];
        if (!total) continue;
        if (total <= s->bank[r]) {
            for (int o = 0; o < 2; o++) s->pl[o].hand[r] += owed[o][r];
            s->bank[r] -= total;
        } else if ((owed[0][r] > 0) + (owed[1][r] > 0) == 1) {
            int o = owed[0][r] ? 0 : 1;
            s->pl[o].hand[r] += s->bank[r];
            s->bank[r] = 0;
        }
    }
}

static void apply(State *s, const Action *a) {
    int p = s->current;
    Player *pl = &s->pl[p];
    switch (a->kind) {
    case A_SETTLE:
        if (s->phase == SETUP_SETTLEMENT) {
            s->vo[a->a] = p;
            s->vl[a->a] = 1;
            pl->settlements_left--;
            s->last_setup_vertex = a->a;
            if (s->setup_index >= 2)
                for (int k = 0; k < VHn[a->a]; k++) {
                    int r = s->hex_res[VH[a->a][k]];
                    if (r != DESERT && s->bank[r] > 0) {
                        pl->hand[r]++;
                        s->bank[r]--;
                    }
                }
            s->phase = SETUP_ROAD;
        } else {
            pay(s, pl, SETTLE_COST);
            s->vo[a->a] = p;
            s->vl[a->a] = 1;
            pl->settlements_left--;
            update_longest_road(s);
        }
        break;
    case A_ROAD:
        if (s->phase == SETUP_ROAD) {
            s->eo[a->a] = p;
            pl->roads_left--;
            update_longest_road(s);
            s->setup_index++;
            if (s->setup_index >= 4) {
                s->current = 0;
                s->turn = 1;
                s->phase = PRE_ROLL;
            } else {
                s->current = SETUP_ORDER[s->setup_index];
                s->phase = SETUP_SETTLEMENT;
            }
        } else if (s->phase == ROAD_BUILDING) {
            s->eo[a->a] = p;
            pl->roads_left--;
            s->free_roads--;
            update_longest_road(s);
            int tmp[NE];
            if (s->free_roads <= 0 || pl->roads_left == 0 || !road_spots(s, p, tmp)) s->phase = s->return_phase;
        } else {
            pay(s, pl, ROAD_COST);
            s->eo[a->a] = p;
            pl->roads_left--;
            update_longest_road(s);
        }
        break;
    case A_CITY:
        pay(s, pl, CITY_COST);
        s->vl[a->a] = 2;
        pl->settlements_left++;
        pl->cities_left--;
        break;
    case A_BUY_DEV: {
        pay(s, pl, DEV_COST);
        int c = s->dev_deck[--s->ndev];
        pl->dev[c]++;
        pl->dev_new[c]++;
        break;
    }
    case A_KNIGHT:
        pl->dev[KNIGHT]--;
        pl->knights++;
        s->dev_played = 1;
        update_largest_army(s);
        s->return_phase = s->phase;
        s->phase = MOVE_ROBBER;
        break;
    case A_RB:
        pl->dev[ROADB]--;
        s->dev_played = 1;
        s->free_roads = pl->roads_left < 2 ? pl->roads_left : 2;
        s->return_phase = s->phase;
        s->phase = ROAD_BUILDING;
        break;
    case A_YOP:
        pl->dev[YOP]--;
        s->dev_played = 1;
        pl->hand[a->a]++;
        s->bank[a->a]--;
        pl->hand[a->b]++;
        s->bank[a->b]--;
        break;
    case A_MONO: {
        pl->dev[MONO]--;
        s->dev_played = 1;
        Player *o = &s->pl[1 - p];
        pl->hand[a->a] += o->hand[a->a];
        o->hand[a->a] = 0;
        break;
    }
    case A_ROLL: {
        int d0, d1;
        if (R.balanced_dice) {
            if (s->ndice <= R.reshuffle_at) {
                int idx[36];
                for (int i = 0; i < 36; i++) idx[i] = i;
                shuffle(idx, 36, &s->rng);
                for (int i = 0; i < 36; i++) {
                    s->dice[i][0] = idx[i] / 6 + 1;
                    s->dice[i][1] = idx[i] % 6 + 1;
                }
                s->ndice = 36;
            }
            s->ndice--;
            d0 = s->dice[s->ndice][0];
            d1 = s->dice[s->ndice][1];
        } else {
            d0 = rand_below(&s->rng, 6) + 1;
            d1 = rand_below(&s->rng, 6) + 1;
        }
        int total = d0 + d1;
        if (total == 7) {
            int any = 0;
            for (int o = 0; o < 2; o++) {
                int n = hand_sum(s->pl[o].hand);
                s->discard_pending[o] = n > R.discard_limit ? n / 2 : 0;
                any |= s->discard_pending[o] > 0;
            }
            s->return_phase = MAIN;
            s->phase = any ? DISCARD : MOVE_ROBBER;
        } else {
            produce(s, total);
            s->phase = MAIN;
        }
        break;
    }
    case A_DISCARD: {
        int d = decider(s);
        s->pl[d].hand[a->a]--;
        s->bank[a->a]++;
        s->discard_pending[d]--;
        if (!s->discard_pending[0] && !s->discard_pending[1]) s->phase = MOVE_ROBBER;
        break;
    }
    case A_ROBBER: {
        s->robber = a->a;
        int victim = -1;
        for (int k = 0; k < 6; k++) {
            int o = s->vo[HV[a->a][k]];
            if (o != -1 && o != p && hand_sum(s->pl[o].hand) > 0) victim = o;
        }
        if (victim != -1) {
            int *vh = s->pl[victim].hand, pick = rand_below(&s->rng, hand_sum(vh)), r;
            for (r = 0; r < 5; r++) {
                if (pick < vh[r]) break;
                pick -= vh[r];
            }
            vh[r]--;
            pl->hand[r]++;
        }
        s->phase = s->return_phase;
        break;
    }
    case A_BANK: {
        int ratios[5];
        trade_ratios(s, p, ratios);
        pl->hand[a->a] -= ratios[a->a];
        s->bank[a->a] += ratios[a->a];
        pl->hand[a->b]++;
        s->bank[a->b]--;
        break;
    }
    case A_PROPOSE:
        memcpy(s->pgive, a->give, sizeof s->pgive);
        memcpy(s->pget, a->get, sizeof s->pget);
        s->has_pending = 1;
        s->trades_proposed++;
        s->phase = DECIDE_TRADE;
        break;
    case A_ACCEPT: {
        Player *o = &s->pl[1 - p];
        for (int r = 0; r < 5; r++) {
            pl->hand[r] += s->pget[r] - s->pgive[r];
            o->hand[r] += s->pgive[r] - s->pget[r];
        }
        s->has_pending = 0;
        s->phase = MAIN;
        break;
    }
    case A_REJECT:
        s->has_pending = 0;
        s->phase = MAIN;
        break;
    case A_END:
        memset(pl->dev_new, 0, sizeof pl->dev_new);
        s->current = (p + 1) % 2;
        s->turn++;
        s->dev_played = 0;
        s->trades_proposed = 0;
        s->phase = PRE_ROLL;
        if (s->turn > R.max_turns) {
            s->phase = GAME_OVER;
            return;
        }
        break;
    }
    if (s->phase != SETUP_SETTLEMENT && s->phase != SETUP_ROAD && s->phase != GAME_OVER &&
        victory_points(s, s->current) >= R.vp_to_win) {
        s->winner = s->current;
        s->phase = GAME_OVER;
    }
}

/* ------------------------------------------------------------- analysis */
static void production(const State *s, int p, int ignore_robber, double *prod) {
    for (int r = 0; r < 5; r++) prod[r] = 0.0;
    for (int h = 0; h < NH; h++) {
        int r = s->hex_res[h];
        if (r == DESERT || (h == s->robber && !ignore_robber)) continue;
        int pp = pips(s->hex_num[h]);
        for (int k = 0; k < 6; k++)
            if (s->vo[HV[h][k]] == p) prod[r] += pp * s->vl[HV[h][k]];
    }
}

static double island_scarcity(const State *s, int resource) {
    int ip[5] = {0};
    double mean = 0.0;
    for (int h = 0; h < NH; h++)
        if (s->hex_res[h] != DESERT) ip[s->hex_res[h]] += pips(s->hex_num[h]);
    for (int r = 0; r < 5; r++) mean += ip[r];
    mean /= 5.0;
    double m = mean / (ip[resource] > 1 ? ip[resource] : 1.0);
    return m < 0.5 ? 0.5 : m > 2.0 ? 2.0 : m;
}

static double vertex_value(const State *s, int v, const double *prod, const Params *w) {
    const int *vp = s->vertex_pips[v];
    double score = 0.0;
    for (int r = 0; r < 5; r++)
        if (vp[r]) {
            double bonus = prod[r] == 0 ? w->new_bonus : 1.0;
            score += vp[r] * w->res[r] * bonus;
        }
    int port = s->vertex_port[v];
    if (port == GENERIC_PORT) score += w->generic_port;
    else if (port >= 0) {
        double total = 0.0;
        for (int r = 0; r < 5; r++) total += prod[r];
        double insurance = w->port_scarcity * island_scarcity(s, port) * total / ((1.0 + prod[port]) * 20.0);
        score += w->specific_port * (prod[port] + vp[port] + insurance);
    }
    return score;
}

static double city_value(const State *s, int v, const Params *w) {
    double t = 0.0;
    for (int r = 0; r < 5; r++) t += s->vertex_pips[v][r] * w->res[r];
    return t;
}

static int best_road(const State *s, int p, const int *edges, int n, const double *prod_in, const Params *w) {
    if (!n) return -1;
    double prod[5];
    if (prod_in) memcpy(prod, prod_in, sizeof prod);
    else production(s, p, 1, prod);
    int tv[NV], nt = 0;
    double tval[NV];
    for (int v = 0; v < NV; v++)
        if (vertex_free(s, v)) {
            tv[nt] = v;
            tval[nt++] = vertex_value(s, v, prod, w);
        }
    if (!nt) return edges[0];
    char net[NV] = {0};
    for (int v = 0; v < NV; v++)
        if (s->vo[v] == p) net[v] = 1;
    for (int e = 0; e < NE; e++)
        if (s->eo[e] == p) net[EV[e][0]] = net[EV[e][1]] = 1;
    int best = edges[0];
    double best_score = -1.0;
    for (int i = 0; i < n; i++) {
        int e = edges[i], a = EV[e][0], b = EV[e][1], tip = net[a] ? b : a;
        double sc = -INFINITY;
        for (int j = 0; j < nt; j++) {
            double x = tval[j] * pow(w->road_decay, DIST[tip][tv[j]]);
            if (x > sc) sc = x;
        }
        if (sc > best_score) {
            best = e;
            best_score = sc;
        }
    }
    return best;
}

static int build_options(const State *s, int p, const Params *w, Option *opts) {
    const Player *pl = &s->pl[p];
    int n = 0, spots[NV], ns = 0, tmp[NE];
    double prod[5];
    production(s, p, 1, prod);
    if (pl->settlements_left > 0) ns = settlement_spots(s, p, 0, spots);
    if (ns) {
        int bv = spots[0];
        double bval = vertex_value(s, bv, prod, w);
        for (int i = 1; i < ns; i++) {
            double x = vertex_value(s, spots[i], prod, w);
            if (x > bval) bval = x, bv = spots[i];
        }
        opts[n++] = (Option){w->settle_prio + bval / w->spot_scale, O_SETTLE, SETTLE_COST, bv};
    }
    if (pl->cities_left > 0) {
        int c[NV], nc = city_spots(s, p, c);
        if (nc) {
            int bv = c[0];
            double bval = city_value(s, bv, w);
            for (int i = 1; i < nc; i++) {
                double x = city_value(s, c[i], w);
                if (x > bval) bval = x, bv = c[i];
            }
            opts[n++] = (Option){w->city_prio + bval / w->spot_scale, O_CITY, CITY_COST, bv};
        }
    }
    if (pl->roads_left > 0 && ((!ns && pl->settlements_left > 0) || w->extra_road > 0)) {
        int nr = road_spots(s, p, tmp), e = best_road(s, p, tmp, nr, prod, w);
        if (e != -1) opts[n++] = (Option){(!ns && pl->settlements_left > 0) ? w->road_prio : w->extra_road, O_ROAD,
                                          ROAD_COST, e};
    }
    if (s->ndev) opts[n++] = (Option){w->dev_prio, O_DEV, DEV_COST, -1};
    return n;
}

static int choose_target(const State *s, int p, const int *hand, const Params *w, Option *out) {
    Option opts[4];
    int n = build_options(s, p, w, opts);
    if (!n) return 0;
    if (!hand) hand = s->pl[p].hand;
    int bi = 0;
    double bk = opts[0].prio / (1 + w->missing_pen * missing_cards(hand, opts[0].cost));
    for (int i = 1; i < n; i++) {
        double k = opts[i].prio / (1 + w->missing_pen * missing_cards(hand, opts[i].cost));
        if (k > bk) bk = k, bi = i;
    }
    *out = opts[bi];
    return 1;
}

static double hand_utility(const int *hand, const Option *opts, int n, const Params *w) {
    double best = 0.0;
    for (int i = 0; i < n; i++) {
        double x = opts[i].prio * 4 / (1 + missing_cards(hand, opts[i].cost));
        if (x > best) best = x;
    }
    int c = hand_sum(hand), over = c - R.discard_limit;
    return best + w->hand_card * c - w->overflow_pen * (over > 0 ? over : 0);
}

/* ------------------------------------------------------------ heuristic */
static Action act0(int kind, int a, int b) {
    Action x;
    memset(&x, 0, sizeof x);
    x.kind = kind;
    x.a = a;
    x.b = b;
    return x;
}

static int legal_main(const State *s, const Action *a) {
    int p = s->current, tmp[NE], n;
    const Player *pl = &s->pl[p];
    const int *h = pl->hand;
    switch (a->kind) {
    case A_SETTLE:
        if (pl->settlements_left <= 0 || !can_afford(h, SETTLE_COST)) return 0;
        n = settlement_spots(s, p, 0, tmp);
        for (int i = 0; i < n; i++)
            if (tmp[i] == a->a) return 1;
        return 0;
    case A_ROAD:
        if (pl->roads_left <= 0 || !can_afford(h, ROAD_COST)) return 0;
        n = road_spots(s, p, tmp);
        for (int i = 0; i < n; i++)
            if (tmp[i] == a->a) return 1;
        return 0;
    case A_CITY:
        return pl->cities_left > 0 && can_afford(h, CITY_COST) && s->vo[a->a] == p && s->vl[a->a] == 1;
    case A_BUY_DEV:
        return s->ndev > 0 && can_afford(h, DEV_COST);
    }
    return 0;
}

static int playable(const State *s, int p, int c) { return s->pl[p].dev[c] - s->pl[p].dev_new[c] > 0; }

static int knight(const State *s, int p, int pre_roll, const Params *w, Action *out) {
    if (s->dev_played || !playable(s, p, KNIGHT)) return 0;
    int robbed = 0;
    for (int k = 0; k < 6; k++)
        if (s->vo[HV[s->robber][k]] == p) robbed = 1;
    if (pre_roll && !robbed && w->knight_eager <= 0) return 0;
    *out = act0(A_KNIGHT, 0, 0);
    return 1;
}

static int dev_play(const State *s, int p, const Option *target, const Params *w, Action *out) {
    if (s->dev_played) return 0;
    const Player *pl = &s->pl[p];
    if (knight(s, p, 0, w, out)) return 1;
    const int *opp = s->pl[1 - p].hand;
    if (playable(s, p, MONO)) {
        int r = 0;
        for (int x = 1; x < 5; x++)
            if (opp[x] > opp[r]) r = x;
        if (opp[r] >= w->mono_min) {
            *out = act0(A_MONO, r, 0);
            return 1;
        }
    }
    if (playable(s, p, YOP) && target) {
        int need[16], nn = 0;
        for (int r = 0; r < 5; r++)
            for (int i = 0; i < target->cost[r] - pl->hand[r]; i++) need[nn++] = r;
        if (nn <= 2) {
            while (nn < 2) {
                int br = 0;
                double bv = w->res[0] * (s->bank[0] > 1);
                for (int r = 1; r < 5; r++) {
                    double x = w->res[r] * (s->bank[r] > 1);
                    if (x > bv) bv = x, br = r;
                }
                need[nn++] = br;
            }
            int a = need[0] < need[1] ? need[0] : need[1], b = need[0] < need[1] ? need[1] : need[0];
            int req = a == b ? 2 : 1;
            if (s->bank[a] >= req && s->bank[b] >= req) {
                *out = act0(A_YOP, a, b);
                return 1;
            }
        }
    }
    if (playable(s, p, ROADB) && pl->roads_left > 0) {
        int tmp[NE];
        if (!target || target->name == O_ROAD || !settlement_spots(s, p, 0, tmp)) {
            if (road_spots(s, p, tmp)) {
                *out = act0(A_RB, 0, 0);
                return 1;
            }
        }
    }
    return 0;
}

static int robber_hex(const State *s, int p, const Params *w) {
    int hs[NH], n = robber_hexes(s, hs), best = hs[0];
    double bv = -INFINITY;
    for (int i = 0; i < n; i++) {
        int h = hs[i], pp = pips(s->hex_num[h]), r = s->hex_res[h];
        double sc = 0.0;
        for (int k = 0; k < 6; k++) {
            int v = HV[h][k], o = s->vo[v];
            if (o == -1) continue;
            double x = pp * s->vl[v] * (r >= 0 ? w->res[r] : 0);
            sc += o != p ? x : -w->robber_self * x;
            if (o != p && hand_sum(s->pl[o].hand) > 0) sc += w->steal_bonus;
        }
        if (sc > bv) bv = sc, best = h;
    }
    return best;
}

static int discard_choice(const State *s, int p, const Params *w) {
    const int *h = s->pl[p].hand;
    Option t;
    const int *cost = choose_target(s, p, NULL, w, &t) ? t.cost : ZERO_COST;
    int best = -1;
    for (int r = 0; r < 5; r++) {
        if (h[r] <= 0) continue;
        if (best < 0) {
            best = r;
            continue;
        }
        int a = h[r] - cost[r], b = h[best] - cost[best];
        if (a > b || (a == b && -w->res[r] > -w->res[best])) best = r;
    }
    return best;
}

static int valid_proposal(const State *s, const int *give, const int *get) {
    if (s->phase != MAIN || !R.player_trades || s->trades_proposed >= R.max_props) return 0;
    if (!hand_sum(give) || !hand_sum(get)) return 0;
    for (int r = 0; r < 5; r++)
        if (give[r] < 0 || get[r] < 0 || (give[r] && get[r])) return 0;
    return can_afford(s->pl[s->current].hand, give);
}

static int suggest_trade(const State *s, int p, const Option *target, const Params *w, Action *out) {
    if (!R.player_trades || s->phase != MAIN) return 0;
    int maxp = (int)w->max_props < R.max_props ? (int)w->max_props : R.max_props;
    if (s->trades_proposed >= maxp) return 0;
    const int *h = s->pl[p].hand, *opp = s->pl[1 - p].hand, *cost = target->cost;
    int want = -1;
    for (int x = 0; x < 5; x++)
        if (h[x] < cost[x] && opp[x] > 0 && (want < 0 || cost[x] - h[x] > cost[want] - h[want])) want = x;
    if (want < 0) return 0;
    int give_r = -1;
    for (int g = 0; g < 5; g++) {
        if (g == want || h[g] - cost[g] < 1) continue;
        if (give_r < 0) {
            give_r = g;
            continue;
        }
        int a = h[g] - cost[g], b = h[give_r] - cost[give_r];
        if (a > b || (a == b && -w->res[g] > -w->res[give_r])) give_r = g;
    }
    if (give_r < 0) return 0;
    int n_give = s->trades_proposed == 0 ? 1 : (h[give_r] - cost[give_r] < 2 ? h[give_r] - cost[give_r] : 2);
    Action a = act0(A_PROPOSE, 0, 0);
    a.give[give_r] = n_give;
    a.get[want] = 1;
    if (!valid_proposal(s, a.give, a.get)) return 0;
    *out = a;
    return 1;
}

static double trade_gain(const State *s, int p, const int *receive, const int *send, const Params *w) {
    int o = 1 - p, me_after[5], op_after[5];
    const int *me = s->pl[p].hand, *op = s->pl[o].hand;
    for (int r = 0; r < 5; r++) {
        me_after[r] = me[r] + receive[r] - send[r];
        op_after[r] = op[r] - receive[r] + send[r];
    }
    Option mo[4], to[4];
    int nm = build_options(s, p, w, mo), nt = build_options(s, o, w, to);
    double mine = hand_utility(me_after, mo, nm, w) - hand_utility(me, mo, nm, w);
    double theirs = hand_utility(op_after, to, nt, w) - hand_utility(op, to, nt, w);
    return mine - theirs;
}

static int should_accept(const State *s, int p, const Params *w) {
    const int *give = s->pgive, *get = s->pget;
    if (!can_afford(s->pl[p].hand, get)) return 0;
    int o = 1 - p;
    if (visible_vp(s, o) >= R.vp_to_win - 2) {
        int op_after[5];
        for (int r = 0; r < 5; r++) op_after[r] = s->pl[o].hand[r] - give[r] + get[r];
        if (can_afford(op_after, SETTLE_COST) || can_afford(op_after, CITY_COST)) return 0;
    }
    return trade_gain(s, p, give, get, w) > w->accept_margin;
}

static Action build_action(const Option *t) {
    static const int kinds[4] = {A_SETTLE, A_CITY, A_ROAD, A_BUY_DEV};
    return act0(kinds[t->name], t->arg < 0 ? 0 : t->arg, 0);
}

static Action decide_main(const State *s, int p, const Params *w) {
    const int *h = s->pl[p].hand;
    Option target;
    int has_t = choose_target(s, p, NULL, w, &target);
    Action a;
    if (has_t) {
        a = build_action(&target);
        if (legal_main(s, &a)) return a;
    }
    if (dev_play(s, p, has_t ? &target : NULL, w, &a)) return a; /* only legal plays are returned */
    if (has_t) {
        int ratios[5], want = -1;
        const int *cost = target.cost;
        trade_ratios(s, p, ratios);
        for (int r = 0; r < 5; r++)
            if (h[r] < cost[r] && s->bank[r] > 0 && (want < 0 || cost[r] - h[r] > cost[want] - h[want])) want = r;
        if (want >= 0) {
            int give = -1;
            for (int g = 0; g < 5; g++)
                if (g != want && h[g] - cost[g] >= ratios[g] &&
                    (give < 0 || (h[g] - cost[g]) - ratios[g] > (h[give] - cost[give]) - ratios[give]))
                    give = g;
            if (give >= 0) return act0(A_BANK, give, want);
        }
        if (w->allow_trades > 0 && suggest_trade(s, p, &target, w, &a)) return a;
    }
    if (hand_sum(h) > R.discard_limit) {
        const Player *pl = &s->pl[p];
        int tmp[NE], n;
        if (can_afford(h, CITY_COST) && pl->cities_left > 0 && (n = city_spots(s, p, tmp)))
            return act0(A_CITY, tmp[0], 0);
        if (can_afford(h, SETTLE_COST) && pl->settlements_left > 0 && (n = settlement_spots(s, p, 0, tmp)))
            return act0(A_SETTLE, tmp[0], 0);
        if (can_afford(h, DEV_COST) && s->ndev > 0) return act0(A_BUY_DEV, 0, 0);
        if (can_afford(h, ROAD_COST) && pl->roads_left > 0 && (n = road_spots(s, p, tmp))) {
            double prod[5];
            production(s, p, 1, prod);
            return act0(A_ROAD, best_road(s, p, tmp, n, prod, w), 0);
        }
    }
    if (s->ndev > 0 && can_afford(h, DEV_COST)) {
        int after[5];
        for (int r = 0; r < 5; r++) after[r] = h[r] - DEV_COST[r];
        if (!has_t || missing_cards(after, target.cost) <= missing_cards(h, target.cost)) return act0(A_BUY_DEV, 0, 0);
    }
    return act0(A_END, 0, 0);
}

static Action decide(const State *s, const Params *w) {
    int p = decider(s), tmp[NE], n;
    Action a;
    switch (s->phase) {
    case SETUP_SETTLEMENT: {
        double prod[5];
        production(s, p, 1, prod);
        n = settlement_spots(s, p, 1, tmp);
        int owned = 0;
        for (int v = 0; v < NV; v++) owned += s->vo[v] == p;
        int bv = tmp[0];
        double best = -1e9;
        if (!owned && w->pair_planning > 0) {
            /* First pick: find the best pair (sum of values, each member scored with
             * the other's production in place), then play the stronger member now. */
            double vals[NV];
            for (int i = 0; i < n; i++) vals[i] = vertex_value(s, tmp[i], prod, w);
            double pair_best = -1e9, v1v = 0.0, v2v = 0.0;
            int bi = 0, bj = 0;
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++) {
                    if (DIST[tmp[i]][tmp[j]] < 2) continue;
                    double prodi[5], prodj[5];
                    for (int r = 0; r < 5; r++) {
                        prodi[r] = prod[r] + s->vertex_pips[tmp[i]][r];
                        prodj[r] = prod[r] + s->vertex_pips[tmp[j]][r];
                    }
                    double x = vertex_value(s, tmp[i], prodj, w) + vertex_value(s, tmp[j], prodi, w);
                    if (x > pair_best) pair_best = x, bi = i, bj = j;
                }
            v1v = vals[bi], v2v = vals[bj];
            bv = v1v >= v2v ? tmp[bi] : tmp[bj];
            return act0(A_SETTLE, bv, 0);
        }
        for (int i = 0; i < n; i++) {
            double x = vertex_value(s, tmp[i], prod, w);
            if (x > best) best = x, bv = tmp[i];
        }
        return act0(A_SETTLE, bv, 0);
    }
    case SETUP_ROAD:
        n = 0;
        for (int k = 0; k < VEn[s->last_setup_vertex]; k++)
            if (s->eo[VE[s->last_setup_vertex][k]] == -1) tmp[n++] = VE[s->last_setup_vertex][k];
        return act0(A_ROAD, best_road(s, p, tmp, n, NULL, w), 0);
    case PRE_ROLL:
        if (knight(s, p, 1, w, &a)) return a;
        return act0(A_ROLL, 0, 0);
    case DISCARD:
        return act0(A_DISCARD, discard_choice(s, p, w), 0);
    case MOVE_ROBBER:
        return act0(A_ROBBER, robber_hex(s, p, w), 0);
    case ROAD_BUILDING:
        n = road_spots(s, p, tmp);
        return act0(A_ROAD, best_road(s, p, tmp, n, NULL, w), 0);
    case DECIDE_TRADE:
        return act0(should_accept(s, p, w) ? A_ACCEPT : A_REJECT, 0, 0);
    }
    return decide_main(s, p, w);
}

/* ----------------------------------------------------------- python API */
static void load_params(const double *x, Params *w) { memcpy(w, x, sizeof *w); }

void cf_init(const int *topo, const int *rules) {
    const int *t = topo;
    for (int h = 0; h < NH; h++)
        for (int k = 0; k < 6; k++) HV[h][k] = *t++;
#define LOAD3(A, N)                                                                                                    \
    for (int v = 0; v < NV; v++) {                                                                                     \
        N[v] = 0;                                                                                                      \
        for (int k = 0; k < 3; k++) {                                                                                  \
            int x = *t++;                                                                                              \
            if (x >= 0) A[v][N[v]++] = x;                                                                              \
        }                                                                                                              \
    }
    LOAD3(VH, VHn)
    LOAD3(VN, VNn)
    LOAD3(VE, VEn)
    for (int e = 0; e < NE; e++) EV[e][0] = *t++, EV[e][1] = *t++;
    for (int h = 0; h < NH; h++) {
        HNn[h] = 0;
        for (int k = 0; k < 6; k++) {
            int x = *t++;
            if (x >= 0) HN[h][HNn[h]++] = x;
        }
    }
    for (int i = 0; i < 9; i++) PORT_SLOTS[i] = *t++;
    for (int a = 0; a < NV; a++)
        for (int b = 0; b < NV; b++) DIST[a][b] = *t++;
    memcpy(&R, rules, sizeof R);
}

int cf_param_count(void) { return NPARAMS; }
int cf_rules_count(void) { return (int)(sizeof R / sizeof(int)); }

/* Flat state layout shared with catan1v1/fast/__init__.py (pack_state / unpack). */
static void unpack(const int *f, State *s) {
    memset(s, 0, sizeof *s);
    for (int h = 0; h < NH; h++) s->hex_res[h] = *f++;
    for (int h = 0; h < NH; h++) s->hex_num[h] = *f++;
    for (int i = 0; i < 9; i++) s->port_edge[i] = *f++;
    for (int i = 0; i < 9; i++) s->port_type[i] = *f++;
    for (int p = 0; p < 2; p++) {
        Player *pl = &s->pl[p];
        for (int r = 0; r < 5; r++) pl->hand[r] = *f++;
        for (int r = 0; r < 5; r++) pl->dev[r] = *f++;
        for (int r = 0; r < 5; r++) pl->dev_new[r] = *f++;
        pl->knights = *f++, pl->roads_left = *f++, pl->settlements_left = *f++, pl->cities_left = *f++;
        pl->road_length = *f++;
    }
    for (int r = 0; r < 5; r++) s->bank[r] = *f++;
    for (int v = 0; v < NV; v++) s->vo[v] = *f++;
    for (int v = 0; v < NV; v++) s->vl[v] = *f++;
    for (int e = 0; e < NE; e++) s->eo[e] = *f++;
    s->robber = *f++;
    s->ndev = *f++;
    for (int i = 0; i < 64; i++) s->dev_deck[i] = *f++;
    s->ndice = *f++;
    for (int i = 0; i < 36; i++) s->dice[i][0] = *f++, s->dice[i][1] = *f++;
    s->phase = *f++, s->setup_index = *f++, s->current = *f++, s->turn = *f++, s->dev_played = *f++;
    s->trades_proposed = *f++, s->has_pending = *f++;
    for (int r = 0; r < 5; r++) s->pgive[r] = *f++;
    for (int r = 0; r < 5; r++) s->pget[r] = *f++;
    s->free_roads = *f++, s->return_phase = *f++, s->discard_pending[0] = *f++, s->discard_pending[1] = *f++;
    s->lr_holder = *f++, s->la_holder = *f++, s->winner = *f++, s->last_setup_vertex = *f++;
    derive_board(s);
}

static void pack(const State *s, int *f) {
    for (int h = 0; h < NH; h++) *f++ = s->hex_res[h];
    for (int h = 0; h < NH; h++) *f++ = s->hex_num[h];
    for (int i = 0; i < 9; i++) *f++ = s->port_edge[i];
    for (int i = 0; i < 9; i++) *f++ = s->port_type[i];
    for (int p = 0; p < 2; p++) {
        const Player *pl = &s->pl[p];
        for (int r = 0; r < 5; r++) *f++ = pl->hand[r];
        for (int r = 0; r < 5; r++) *f++ = pl->dev[r];
        for (int r = 0; r < 5; r++) *f++ = pl->dev_new[r];
        *f++ = pl->knights, *f++ = pl->roads_left, *f++ = pl->settlements_left, *f++ = pl->cities_left;
        *f++ = pl->road_length;
    }
    for (int r = 0; r < 5; r++) *f++ = s->bank[r];
    for (int v = 0; v < NV; v++) *f++ = s->vo[v];
    for (int v = 0; v < NV; v++) *f++ = s->vl[v];
    for (int e = 0; e < NE; e++) *f++ = s->eo[e];
    *f++ = s->robber;
    *f++ = s->ndev;
    for (int i = 0; i < 64; i++) *f++ = s->dev_deck[i];
    *f++ = s->ndice;
    for (int i = 0; i < 36; i++) *f++ = s->dice[i][0], *f++ = s->dice[i][1];
    *f++ = s->phase, *f++ = s->setup_index, *f++ = s->current, *f++ = s->turn, *f++ = s->dev_played;
    *f++ = s->trades_proposed, *f++ = s->has_pending;
    for (int r = 0; r < 5; r++) *f++ = s->pgive[r];
    for (int r = 0; r < 5; r++) *f++ = s->pget[r];
    *f++ = s->free_roads, *f++ = s->return_phase, *f++ = s->discard_pending[0], *f++ = s->discard_pending[1];
    *f++ = s->lr_holder, *f++ = s->la_holder, *f++ = s->winner, *f++ = s->last_setup_vertex;
}

static void action_out(const Action *a, int *out) {
    out[0] = a->kind, out[1] = a->a, out[2] = a->b;
    for (int r = 0; r < 5; r++) out[3 + r] = a->give[r], out[8 + r] = a->get[r];
}
static void action_in(const int *in, Action *a) {
    a->kind = in[0], a->a = in[1], a->b = in[2];
    for (int r = 0; r < 5; r++) a->give[r] = in[3 + r], a->get[r] = in[8 + r];
}

void cf_decide(const int *flat, const double *params, int *out) {
    State s;
    Params w;
    unpack(flat, &s);
    load_params(params, &w);
    Action a = decide(&s, &w);
    action_out(&a, out);
}

void cf_apply(int *flat, const int *action, uint64_t seed) {
    State s;
    Action a;
    unpack(flat, &s);
    s.rng = seed;
    action_in(action, &a);
    apply(&s, &a);
    pack(&s, flat);
}

/* Play one game; seat 0 uses p0, seat 1 uses p1. out = {winner, turns, vp0, vp1}. */
void cf_play_game(const double *p0, const double *p1, uint64_t seed, int *out) {
    Params w[2];
    load_params(p0, &w[0]);
    load_params(p1, &w[1]);
    State s;
    new_game(&s, seed);
    int guard = 0;
    while (s.phase != GAME_OVER && guard++ < 200000) {
        Action a = decide(&s, &w[decider(&s)]);
        apply(&s, &a);
    }
    out[0] = s.winner, out[1] = s.turn, out[2] = victory_points(&s, 0), out[3] = victory_points(&s, 1);
}

/* Games first..first+n-1 between A and B, A in seat g%2, board seed base+g.
 * out = {wins_a, wins_b, draws, total_turns, vp_a_total, vp_b_total}. */
void cf_play_match(const double *pa, const double *pb, int first, int n, uint64_t base, long long *out) {
    for (int i = 0; i < 6; i++) out[i] = 0;
    for (int g = first; g < first + n; g++) {
        int r[4], a_seat = g % 2;
        if (a_seat == 0) cf_play_game(pa, pb, base + (uint64_t)g, r);
        else cf_play_game(pb, pa, base + (uint64_t)g, r);
        if (r[0] < 0) out[2]++;
        else if (r[0] == a_seat) out[0]++;
        else out[1]++;
        out[3] += r[1];
        out[4] += r[2 + a_seat];
        out[5] += r[3 - a_seat];
    }
}

/* Debug helper: build options for player p. out = n, then (name, arg, prio*1e6) per option. */
void cf_options(const int *flat, const double *params, int p, long long *out) {
    State s;
    Params w;
    unpack(flat, &s);
    load_params(params, &w);
    Option o[4];
    int n = build_options(&s, p, &w, o);
    out[0] = n;
    for (int i = 0; i < n; i++) out[1 + 3 * i] = o[i].name, out[2 + 3 * i] = o[i].arg, out[3 + 3 * i] = (long long)llround(o[i].prio * 1e6);
}
