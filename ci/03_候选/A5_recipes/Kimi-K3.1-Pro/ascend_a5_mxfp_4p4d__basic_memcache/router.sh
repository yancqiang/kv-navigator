#!/bin/bash
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 0.0.0.0 --port $ROUTER_PORT --prefiller-hosts $PREFILL_NODE_1 --prefiller-ports 8000 --decoder-hosts $DECODE_NODE_1 $DECODE_NODE_2 $DECODE_NODE_3 $DECODE_NODE_4 --decoder-ports 8001 8001 8001 8001
