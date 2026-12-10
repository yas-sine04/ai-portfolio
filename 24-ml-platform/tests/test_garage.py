import json

import httpx

from mlplatform import garage


def test_setup_creates_buckets_keys_and_exact_permissions():
    state = {"layout": [], "buckets": {}, "keys": {}, "grants": {}}

    def handler(request: httpx.Request) -> httpx.Response:
        path, body = request.url.path, json.loads(request.content or b"{}")
        if path == "/v2/GetClusterStatus":
            return httpx.Response(200, json={"nodes": [{"id": "n1"}]})
        if path == "/v2/GetClusterLayout":
            return httpx.Response(200, json={"version": len(state["layout"]), "roles": state["layout"]})
        if path == "/v2/UpdateClusterLayout":
            state["layout"] = body["roles"]
            return httpx.Response(200, json={})
        if path == "/v2/ApplyClusterLayout":
            return httpx.Response(200, json={})
        if path == "/v2/GetBucketInfo":
            alias = request.url.params["globalAlias"]
            return httpx.Response(200, json={"id": alias}) if alias in state["buckets"] else httpx.Response(404)
        if path == "/v2/CreateBucket":
            state["buckets"][body["globalAlias"]] = True
            return httpx.Response(200, json={"id": body["globalAlias"]})
        if path == "/v2/GetKeyInfo":
            return httpx.Response(200, json={}) if request.url.params["id"] in state["keys"] else httpx.Response(404)
        if path == "/v2/ImportKey":
            state["keys"][body["accessKeyId"]] = body["name"]
            return httpx.Response(200, json={})
        if path in ("/v2/AllowBucketKey", "/v2/DenyBucketKey"):
            k = (body["accessKeyId"], body["bucketId"])
            cur = state["grants"].get(k, {"read": False, "write": False, "owner": False})
            for perm, on in body["permissions"].items():
                if on:
                    cur[perm] = path.endswith("AllowBucketKey")
            state["grants"][k] = cur
            return httpx.Response(200, json={})
        return httpx.Response(500)

    keys = {name: (f"GK{name}", "secret") for name in garage.GRANTS}
    for _ in range(2):                                      # idempotent : le second passage ne change rien
        garage.setup("http://garage:3903", "jeton", keys, log=lambda s: None, transport=httpx.MockTransport(handler))
    assert sorted(state["buckets"]) == sorted(garage.BUCKETS) and len(state["layout"]) == 1
    g = state["grants"]
    assert g[("GKapi", "evenements")] == {"read": False, "write": True, "owner": False}     # écriture seule
    assert g[("GKapi", "lac")] == {"read": False, "write": False, "owner": False}
    assert g[("GKpipeline", "lac")] == {"read": True, "write": False, "owner": False}
    assert g[("GKpipeline", "mlflow")] == {"read": False, "write": False, "owner": False}
