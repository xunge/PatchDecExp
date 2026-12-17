export PYTHONPATH="$PWD/.deps:$PWD"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$PWD/.venv/bin:$PATH"
