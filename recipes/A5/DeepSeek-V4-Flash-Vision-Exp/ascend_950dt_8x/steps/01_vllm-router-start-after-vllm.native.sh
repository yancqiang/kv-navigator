vllm-router \
  --host 0.0.0.0 \
  --port 8000 \
  --policy consistent_hash \
  --intra-node-data-parallel-size 4 \
  --worker-urls http://localhost:8100 \
  --worker-startup-timeout-secs 1800
