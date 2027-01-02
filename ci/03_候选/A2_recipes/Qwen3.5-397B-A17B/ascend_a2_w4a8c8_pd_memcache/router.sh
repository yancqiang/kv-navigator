source <(sed 's/\r$//' "$(dirname "$0")/00_env.sh")
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port $ROUTER_PORT --prefiller-hosts $PREFILL_NODE_1 --prefiller-ports 30050 --decoder-hosts $DECODE_NODE_1 --decoder-ports 30060
