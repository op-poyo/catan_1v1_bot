#!/bin/bash
# Long PPO run of hex2 + attention + extra heads; restarts from the latest checkpoint if the process dies.
cd /home/ubuntu/repos/catan-1v1-bot
export PYTHONPATH=.
HOURS=${HOURS:-24}
END=$(( $(date +%s) + HOURS * 3600 ))
INIT=models/hex2_u425.pt
WARM=1000000000
while [ $(date +%s) -lt $END ]; do
  LEFT=$(python3 -c "print(($END - $(date +%s)) / 3600)")
  .venv/bin/python -m catan1v1.rl.hexzero ppo --init $INIT --out models/plus.pt --attn 3 --aux 0.1 --lr 5e-5 \
    --aux-warmup $WARM --hours $LEFT --eval-every 150 --log runs/plus/long.log --seed $RANDOM
  INIT=models/plus.pt
  WARM=1000000000
  [ -f models/plus.pt ] || INIT=models/hex2_u425.pt
  sleep 10
done
echo LONG_DONE >> runs/plus/long.log
