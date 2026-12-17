source env.sh
for rank in 0 16 64; do
  dir=runs/fit$rank
  until [ -s "$dir/train.json" ]; do sleep 2; done
  CUDA_VISIBLE_DEVICES=0 python -u generate.py "$dir" mini >"$dir/gen.log" 2>&1
done
