/* Batched environment over the C engine for GPU self-play training.
 *
 * Adds what catan_fast.c lacks for learning: the 311-action index space of
 * catan1v1/rl/action_space.py, legal masks, the 906-float observation of
 * catan1v1/rl/encoding.py, and many games stepped in parallel with OpenMP.
 * tests/test_vec.py checks masks and observations against Python.
 *
 * With jv mode on, two jvstokes/catan rules are enforced so training matches
 * the benchmark: the friendly robber also protects the mover, and a resource
 * received from a bank trade cannot be given in a bank trade the same turn.
 */
#include "catan_fast.c"

#include <omp.h>

#define NA 311
#define OBS 906
enum {
    I_SETTLE = 0, I_ROAD = 54, I_CITY = 126, I_BUY = 180, I_KNIGHT = 181, I_RB = 182, I_YOP = 183, I_MONO = 198,
    I_ROLL = 203, I_DISC = 204, I_ROB = 209, I_BANK = 228, I_PROP = 248, I_ACCEPT = 308, I_REJECT = 309, I_END = 310
};

typedef struct {
    State s;
    int traded_for[5];
} Env;

static Action ATAB[NA];
static int JV = 0, NENV = 0;
static Env *ENVS = NULL;

static int pair_index(int g, int t) { return g * 4 + (t < g ? t : t - 1); }
static int yop_index(int a, int b) {
    if (a > b) { int x = a; a = b; b = x; }
    int i = 0;
    for (int x = 0; x < 5; x++)
        for (int y = x; y < 5; y++, i++)
            if (x == a && y == b) return i;
    return -1;
}

static void build_table(void) {
    memset(ATAB, 0, sizeof ATAB);
    for (int v = 0; v < NV; v++) ATAB[I_SETTLE + v] = act0(A_SETTLE, v, 0), ATAB[I_CITY + v] = act0(A_CITY, v, 0);
    for (int e = 0; e < NE; e++) ATAB[I_ROAD + e] = act0(A_ROAD, e, 0);
    ATAB[I_BUY] = act0(A_BUY_DEV, 0, 0), ATAB[I_KNIGHT] = act0(A_KNIGHT, 0, 0), ATAB[I_RB] = act0(A_RB, 0, 0);
    for (int a = 0; a < 5; a++)
        for (int b = a; b < 5; b++) ATAB[I_YOP + yop_index(a, b)] = act0(A_YOP, a, b);
    for (int r = 0; r < 5; r++)
        ATAB[I_MONO + r] = act0(A_MONO, r, 0), ATAB[I_DISC + r] = act0(A_DISCARD, r, 0);
    ATAB[I_ROLL] = act0(A_ROLL, 0, 0);
    for (int h = 0; h < NH; h++) ATAB[I_ROB + h] = act0(A_ROBBER, h, 0);
    static const int shapes[3][2] = {{1, 1}, {2, 1}, {1, 2}};
    for (int g = 0; g < 5; g++)
        for (int t = 0; t < 5; t++) {
            if (g == t) continue;
            int pi = pair_index(g, t);
            ATAB[I_BANK + pi] = act0(A_BANK, g, t);
            for (int k = 0; k < 3; k++) {
                Action *a = &ATAB[I_PROP + pi * 3 + k];
                *a = act0(A_PROPOSE, 0, 0);
                a->give[g] = shapes[k][0];
                a->get[t] = shapes[k][1];
            }
        }
    ATAB[I_ACCEPT] = act0(A_ACCEPT, 0, 0), ATAB[I_REJECT] = act0(A_REJECT, 0, 0), ATAB[I_END] = act0(A_END, 0, 0);
}

static int action_index(const Action *a) {
    switch (a->kind) {
    case A_SETTLE: return I_SETTLE + a->a;
    case A_ROAD: return I_ROAD + a->a;
    case A_CITY: return I_CITY + a->a;
    case A_BUY_DEV: return I_BUY;
    case A_KNIGHT: return I_KNIGHT;
    case A_RB: return I_RB;
    case A_YOP: return I_YOP + yop_index(a->a, a->b);
    case A_MONO: return I_MONO + a->a;
    case A_ROLL: return I_ROLL;
    case A_DISCARD: return I_DISC + a->a;
    case A_ROBBER: return I_ROB + a->a;
    case A_BANK: return I_BANK + pair_index(a->a, a->b);
    case A_PROPOSE:
        for (int i = I_PROP; i < I_ACCEPT; i++)
            if (!memcmp(ATAB[i].give, a->give, sizeof a->give) && !memcmp(ATAB[i].get, a->get, sizeof a->get)) return i;
        return -1;
    case A_ACCEPT: return I_ACCEPT;
    case A_REJECT: return I_REJECT;
    case A_END: return I_END;
    }
    return -1;
}

/* ------------------------------------------------------------ legality */
static int jv_robber_hexes(const State *s, int *out) {
    int prot[2], n = 0;
    for (int o = 0; o < 2; o++) prot[o] = visible_vp(s, o) <= R.friendly_max_vp;
    for (int h = 0; h < NH; h++) {
        if (h == s->robber) continue;
        int blocked = 0;
        for (int k = 0; k < 6 && !blocked; k++) {
            int o = s->vo[HV[h][k]];
            blocked = o != -1 && prot[o];
        }
        if (!blocked) out[n++] = h;
    }
    if (!n)
        for (int h = 0; h < NH; h++)
            if (h != s->robber) out[n++] = h;
    return n;
}

static void dev_plays_mask(const State *s, uint8_t *m) {
    if (s->dev_played) return;
    int p = s->current, tmp[NE];
    const Player *pl = &s->pl[p];
    if (playable(s, p, KNIGHT)) m[I_KNIGHT] = 1;
    if (playable(s, p, ROADB) && pl->roads_left > 0 && road_spots(s, p, tmp)) m[I_RB] = 1;
    if (playable(s, p, YOP))
        for (int a = 0; a < 5; a++)
            for (int b = a; b < 5; b++) {
                int need = a == b ? 2 : 1;
                if (s->bank[a] >= need && s->bank[b] >= need) m[I_YOP + yop_index(a, b)] = 1;
            }
    if (playable(s, p, MONO))
        for (int r = 0; r < 5; r++) m[I_MONO + r] = 1;
}

static void legal_mask(const State *s, const int *traded_for, uint8_t *m) {
    memset(m, 0, NA);
    int p = s->current, tmp[NE], n;
    const Player *pl = &s->pl[p];
    const int *h = pl->hand;
    switch (s->phase) {
    case GAME_OVER: return;
    case SETUP_SETTLEMENT:
        n = settlement_spots(s, p, 1, tmp);
        for (int i = 0; i < n; i++) m[I_SETTLE + tmp[i]] = 1;
        return;
    case SETUP_ROAD: {
        int v = s->last_setup_vertex;
        for (int k = 0; k < VEn[v]; k++)
            if (s->eo[VE[v][k]] == -1) m[I_ROAD + VE[v][k]] = 1;
        return;
    }
    case PRE_ROLL:
        m[I_ROLL] = 1;
        dev_plays_mask(s, m);
        return;
    case DISCARD: {
        int d = decider(s);
        for (int r = 0; r < 5; r++)
            if (s->pl[d].hand[r] > 0) m[I_DISC + r] = 1;
        return;
    }
    case MOVE_ROBBER:
        n = (JV && R.friendly_robber) ? jv_robber_hexes(s, tmp) : robber_hexes(s, tmp);
        for (int i = 0; i < n; i++) m[I_ROB + tmp[i]] = 1;
        return;
    case ROAD_BUILDING:
        n = road_spots(s, p, tmp);
        for (int i = 0; i < n; i++) m[I_ROAD + tmp[i]] = 1;
        return;
    case DECIDE_TRADE:
        m[I_REJECT] = 1;
        if (can_afford(s->pl[1 - p].hand, s->pget)) m[I_ACCEPT] = 1;
        return;
    }
    /* MAIN */
    if (pl->roads_left > 0 && can_afford(h, ROAD_COST)) {
        n = road_spots(s, p, tmp);
        for (int i = 0; i < n; i++) m[I_ROAD + tmp[i]] = 1;
    }
    if (pl->settlements_left > 0 && can_afford(h, SETTLE_COST)) {
        n = settlement_spots(s, p, 0, tmp);
        for (int i = 0; i < n; i++) m[I_SETTLE + tmp[i]] = 1;
    }
    if (pl->cities_left > 0 && can_afford(h, CITY_COST)) {
        n = city_spots(s, p, tmp);
        for (int i = 0; i < n; i++) m[I_CITY + tmp[i]] = 1;
    }
    if (s->ndev > 0 && can_afford(h, DEV_COST)) m[I_BUY] = 1;
    dev_plays_mask(s, m);
    int ratios[5];
    trade_ratios(s, p, ratios);
    for (int g = 0; g < 5; g++) {
        if (h[g] < ratios[g] || (JV && traded_for[g])) continue;
        for (int t = 0; t < 5; t++)
            if (t != g && s->bank[t] > 0) m[I_BANK + pair_index(g, t)] = 1;
    }
    if (R.player_trades && s->trades_proposed < R.max_props) {
        const int *oh = s->pl[1 - p].hand;
        static const int shapes[3][2] = {{1, 1}, {2, 1}, {1, 2}};
        for (int g = 0; g < 5; g++)
            for (int t = 0; t < 5; t++) {
                if (g == t || !h[g] || !oh[t]) continue;
                for (int k = 0; k < 3; k++)
                    if (h[g] >= shapes[k][0] && oh[t] >= shapes[k][1]) m[I_PROP + pair_index(g, t) * 3 + k] = 1;
            }
    }
    m[I_END] = 1;
}

/* ----------------------------------------------------------- observation */
static void encode(const State *s, int me, float *x) {
    int op = 1 - me;
    for (int h = 0; h < NH; h++) {
        for (int k = 0; k < 6; k++) x[k] = 0.f;
        x[s->hex_res[h] == DESERT ? 5 : s->hex_res[h]] = 1.f;
        x[6] = pips(s->hex_num[h]) / 5.f;
        x[7] = s->robber == h;
        x += 8;
    }
    for (int v = 0; v < NV; v++) {
        int o = s->vo[v], l = s->vl[v];
        x[0] = o == me && l == 1, x[1] = o == me && l == 2, x[2] = o == op && l == 1, x[3] = o == op && l == 2;
        for (int k = 0; k < 6; k++) x[4 + k] = 0.f;
        if (s->vertex_port[v] >= 0) x[4 + s->vertex_port[v]] = 1.f;
        x += 10;
    }
    for (int e = 0; e < NE; e++) x[0] = s->eo[e] == me, x[1] = s->eo[e] == op, x += 2;
    for (int i = 0; i < 2; i++) {
        int p = i == 0 ? me : op;
        const Player *pl = &s->pl[p];
        for (int r = 0; r < 5; r++) *x++ = pl->hand[r] / 10.f;
        *x++ = hand_sum(pl->hand) / 20.f;
        if (p == me)
            for (int c = 0; c < 5; c++) *x++ = pl->dev[c] / 5.f;
        else {
            *x++ = hand_sum(pl->dev) / 5.f;
            for (int c = 0; c < 4; c++) *x++ = 0.f;
        }
        *x++ = pl->knights / 5.f;
        *x++ = pl->road_length / 15.f;
        *x++ = visible_vp(s, p) / (float)R.vp_to_win;
        *x++ = (p == me ? victory_points(s, p) : visible_vp(s, p)) / (float)R.vp_to_win;
        *x++ = pl->roads_left / 15.f, *x++ = pl->settlements_left / 5.f, *x++ = pl->cities_left / 4.f;
        *x++ = s->current == p;
        *x++ = s->lr_holder == p, *x++ = s->la_holder == p;
    }
    for (int r = 0; r < 5; r++) *x++ = s->bank[r] / (float)R.bank_size;
    for (int ph = 0; ph <= GAME_OVER; ph++) *x++ = s->phase == ph;
    *x++ = s->ndev / 25.f;
    *x++ = (s->turn < 200 ? s->turn : 200) / 200.f;
    *x++ = s->trades_proposed / 3.f;
    *x++ = decider(s) == me;
    for (int r = 0; r < 5; r++) *x++ = s->has_pending ? s->pgive[r] / 4.f : 0.f;
    for (int r = 0; r < 5; r++) *x++ = s->has_pending ? s->pget[r] / 4.f : 0.f;
}

/* ------------------------------------------------------------ stepping */
static int count_legal(const uint8_t *m, int *only) {
    int n = 0;
    for (int i = 0; i < NA; i++)
        if (m[i]) n++, *only = i;
    return n;
}

static void env_apply(Env *e, int idx) {
    const Action *a = &ATAB[idx];
    apply(&e->s, a);
    if (a->kind == A_BANK) e->traded_for[a->b] = 1;
    else if (a->kind == A_END) memset(e->traded_for, 0, sizeof e->traded_for);
}

/* Apply single-choice decisions until a real choice or the end. Returns how many were applied. */
static int skip_forced(Env *e) {
    uint8_t m[NA];
    int n = 0, only = -1;
    while (e->s.phase != GAME_OVER && n < 100000) {
        legal_mask(&e->s, e->traded_for, m);
        if (count_legal(m, &only) != 1) break;
        env_apply(e, only);
        n++;
    }
    return n;
}

int cv_num_actions(void) { return NA; }
int cv_obs_size(void) { return OBS; }

/* Grow the env pool to at least n games (existing games are kept). */
void cv_setup(int n, int jv) {
    build_table();
    JV = jv;
    if (n > NENV) {
        ENVS = realloc(ENVS, (size_t)n * sizeof *ENVS);
        memset(ENVS + NENV, 0, (size_t)(n - NENV) * sizeof *ENVS);
        NENV = n;
    }
}

void cv_threads(int t) { omp_set_num_threads(t); }

void cv_reset(int n, const int *ids, const uint64_t *seeds) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        Env *e = &ENVS[ids[i]];
        memset(e->traded_for, 0, sizeof e->traded_for);
        new_game(&e->s, seeds[i]);
        skip_forced(e);
    }
}

/* Observation and mask from the deciding player's view; dec[i] = deciding seat. */
void cv_observe(int n, const int *ids, float *obs, uint8_t *mask, int *dec) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        const Env *e = &ENVS[ids[i]];
        int d = decider(&e->s);
        dec[i] = d;
        encode(&e->s, d, obs + (size_t)i * OBS);
        legal_mask(&e->s, e->traded_for, mask + (size_t)i * NA);
    }
}

void cv_observe_as(int n, const int *ids, const int *players, float *obs) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) encode(&ENVS[ids[i]].s, players[i], obs + (size_t)i * OBS);
}

/* Apply acts[i] in env ids[i] (then any forced moves). out[i] = -2 if the action was illegal (not applied),
 * -1 if the game goes on, else the winner (0/1) or 2 for a draw. */
void cv_step(int n, const int *ids, const int *acts, int *out) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        Env *e = &ENVS[ids[i]];
        uint8_t m[NA];
        legal_mask(&e->s, e->traded_for, m);
        if (acts[i] < 0 || acts[i] >= NA || !m[acts[i]]) {
            out[i] = -2;
            continue;
        }
        env_apply(e, acts[i]);
        skip_forced(e);
        out[i] = e->s.phase != GAME_OVER ? -1 : (e->s.winner < 0 ? 2 : e->s.winner);
    }
}

/* Heuristic action indices for the deciding player; illegal picks fall back to END_TURN or the first legal move. */
void cv_heuristic(int n, const int *ids, const double *params, int *acts) {
    Params w;
    load_params(params, &w);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        const Env *e = &ENVS[ids[i]];
        Action a = decide(&e->s, &w);
        int idx = action_index(&a);
        uint8_t m[NA];
        legal_mask(&e->s, e->traded_for, m);
        if (idx < 0 || !m[idx]) {
            if (m[I_END]) idx = I_END;
            else
                for (idx = 0; idx < NA && !m[idx]; idx++) {}
        }
        acts[i] = idx;
    }
}

/* out[4i..] = turn, vp0, vp1, phase */
void cv_info(int n, const int *ids, int *out) {
    for (int i = 0; i < n; i++) {
        const State *s = &ENVS[ids[i]].s;
        out[4 * i] = s->turn, out[4 * i + 1] = victory_points(s, 0), out[4 * i + 2] = victory_points(s, 1);
        out[4 * i + 3] = s->phase;
    }
}

void cv_get_flat(int id, int *flat) { pack(&ENVS[id].s, flat); }

/* Parity helpers on a flat state from catan1v1.fast.pack_state (jv rules off). */
void cv_flat_mask(const int *flat, uint8_t *mask) {
    State s;
    int tf[5] = {0};
    unpack(flat, &s);
    int jv = JV;
    JV = 0;
    legal_mask(&s, tf, mask);
    JV = jv;
}

void cv_flat_encode(const int *flat, int player, float *obs) {
    State s;
    unpack(flat, &s);
    encode(&s, player, obs);
}

int cv_flat_index(const int *action) {
    Action a;
    action_in(action, &a);
    return action_index(&a);
}

/* ------------------------------------------------------------------ search support */

/* Load a packed state (``pack_state``) and the current player's same-turn bank receipts into game ``id``. */
void cv_set_flat(int id, const int *flat, const int *traded_for) {
    Env *e = &ENVS[id];
    unpack(flat, &e->s);
    for (int r = 0; r < 5; r++) e->traded_for[r] = traded_for ? traded_for[r] : 0;
}

/* Copy game src[i] into dst[i] with a fresh rng. When ``viewer[i] >= 0`` the information hidden from that
 * player is resampled: the opponent's unplayed dev cards are redrawn from (their cards + deck), the deck is
 * reshuffled and the unused balanced-dice bag is reshuffled. */
void cv_clone(int n, const int *src, const int *dst, const uint64_t *seeds, const int *viewer) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        Env *e = &ENVS[dst[i]];
        *e = ENVS[src[i]];
        State *s = &e->s;
        s->rng = seeds[i] * 0x2545F4914F6CDD1DULL + 7;
        if (viewer[i] < 0) continue;
        Player *op = &s->pl[1 - viewer[i]];
        int pool[96], np = 0, held = 0, held_new = 0;
        for (int c = 0; c < 5; c++) {
            for (int k = 0; k < op->dev[c]; k++) pool[np++] = c;
            for (int k = 0; k < op->dev_new[c]; k++) pool[np++] = c;
            held += op->dev[c];
            held_new += op->dev_new[c];
            op->dev[c] = op->dev_new[c] = 0;
        }
        for (int k = 0; k < s->ndev; k++) pool[np++] = s->dev_deck[k];
        shuffle(pool, np, &s->rng);
        int k = 0;
        for (; k < held; k++) op->dev[pool[k]]++;
        for (; k < held + held_new; k++) op->dev_new[pool[k]]++;
        for (int j = 0; j < s->ndev; j++) s->dev_deck[j] = pool[k++];
        if (s->ndice > 1) {
            int idx[36];
            for (int j = 0; j < s->ndice; j++) idx[j] = j;
            shuffle(idx, s->ndice, &s->rng);
            int tmp[36][2];
            for (int j = 0; j < s->ndice; j++) tmp[j][0] = s->dice[idx[j]][0], tmp[j][1] = s->dice[idx[j]][1];
            memcpy(s->dice, tmp, sizeof(int) * 2 * (size_t)s->ndice);
        }
    }
}

int cv_jv(void) { return JV; }
