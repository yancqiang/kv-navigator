# Check for default_kv_lease_ttl=300000 in the Master startup log.
mooncake_master --rpc_port=50088 --metrics_port=19003 --default_kv_lease_ttl=300000
