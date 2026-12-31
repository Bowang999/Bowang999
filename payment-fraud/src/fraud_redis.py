# -*- coding: utf-8 -*-
"""可选的 Redis 状态存储，接口与 MemoryStore 相同（get/set/size）。每个实体一条 JSON，带空闲过期时间。
只连接本机；键前缀用于区分不同回放，不清空整个库。
限制：读改写不是原子的，只支持单进程写入；多进程需要按实体分片或改用 Lua 脚本。"""
import json


class RedisStore:
    def __init__(s, url="redis://127.0.0.1:6379/0", prefix="fraud:", ttl_sec=None):
        import redis
        host = url.split("//")[1].split("/")[0].split("@")[-1].split(":")[0]
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("本原型只允许连接本机 Redis")
        s.r, s.p, s.ttl = redis.Redis.from_url(url), prefix, ttl_sec
        s.r.ping()

    def get(s, k):
        v = s.r.get(s.p + k)
        if v is None:
            return None
        d = json.loads(v)
        d["ev"] = [tuple(x) for x in d["ev"]]
        return d

    def set(s, k, v):
        s.r.set(s.p + k, json.dumps(v, ensure_ascii=False), ex=s.ttl)

    def size(s):
        return sum(1 for _ in s.r.scan_iter(s.p + "*", count=1000))
