import sys
from catan1v1.rl import hexzero as H, jvsearch as J
G = int(sys.argv[1])
jv = J.make_player("jv", None, G)
for name, m, spec in [("u4200 belief", "models/plus_u4200.pt", "sims=256,belief=1"),
                      ("u4200", "models/plus_u4200.pt", "sims=256"),
                      ("hex2_u425", "models/hex2_u425.pt", "sims=256")]:
    r = J.match(J.search_player(H.load(m), G, spec), jv, G, seed=777)
    print(name, f"{r['rate']:.1%} ({r['lo']:.1%}-{r['hi']:.1%}) n={G}", flush=True)
