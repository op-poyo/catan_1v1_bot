set -x
for L in se bce; do
  uv run python -m catan1v1.rl.hexzero ppo --init models/plus_u4200.pt --out models/vl_$L.pt --attn 3 --aux 0.1 --aux-warmup 1000000000 \
    --lr 5e-5 --hours 3 --updates 300 --eval-every 300 --seed 11 --vloss $L --log results/vloss/ppo_$L.log > results/vloss/ppo_$L.out 2>&1
done
for M in plus_u4200 vl_se vl_bce; do
  uv run python -m catan1v1.rl.hexzero eval --model models/$M.pt --games 4000 --opp jv > results/vloss/eval_$M.txt 2>&1
done
echo ALLDONE
