#!/usr/bin/env python3
"""Standalone MemCache LocalService（二级缓存：只贡献 DRAM，不启用 SSD）。

用法（每台节点，容器内）：
  export MMC_LOCAL_CONFIG_PATH=<POOL_CFG_DIR>/mmc-local-standalone.conf
  python3 -u memcache_standalone.py
"""
import time

from memcache_hybrid import DistributedObjectStore

store = DistributedObjectStore()
result = store.init(0)
if result != 0:
    raise RuntimeError(f"Failed to initialize Memcache: {result}")
print("Successfully initialized Memcache")
while True:
    time.sleep(1)
