docker run --device /dev/davinci0 --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  --privileged --net=host --shm-size=1g \
  -v ~/.cache/modelscope:/root/.cache/modelscope \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=512 \
  -e VLLM_USE_MODELSCOPE=True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-a5 \
  vllm serve Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8 \
  --host 0.0.0.0 \
  --port 8000 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-gb 0 \
  --mm-processor-cache-type shm \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding":true}' \
  --gpu-memory-utilization 0.9 \
  --kv-cache-dtype mxfp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --tensor-parallel-size 1 \
  --mm-encoder-tp-mode data
