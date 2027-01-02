source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
docker run --rm --network host --entrypoint python quay.io/ascend/vllm-ascend:v0.34.0rc1 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port 8080 --prefiller-hosts $PREFILL_NODE_1 --prefiller-ports 18081 --decoder-hosts $DECODE_NODE_1 --decoder-ports 18188
