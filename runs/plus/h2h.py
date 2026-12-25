from catan1v1.rl import hexzero as H
from catan1v1.rl import jvsearch as J

G = 800
a = J.search_player(H.load("models/plus_u4200.pt"), G, "sims=256")
b = J.search_player(H.load("models/hex2_u425.pt"), G, "sims=256")
r = J.match(a, b, G, seed=778)
print(f"u4200 vs hex2_u425 (both 256 sims): {r['rate']:.1%} ({r['lo']:.1%}-{r['hi']:.1%}) n={G}", flush=True)
