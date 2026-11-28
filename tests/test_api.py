# -*- coding: utf-8 -*-
"""Quick smoke test for MetroSafe AI FastAPI endpoints."""
import httpx

BASE_URL = "http://127.0.0.1:8000"


def main():
    with httpx.Client(base_url=BASE_URL, timeout=30.0) as client:
        r = client.get("/api/v1/health")
        print("GET /api/v1/health ->", r.status_code, r.json())
        assert r.status_code == 200

        r = client.get("/api/v1/modules")
        print("GET /api/v1/modules ->", r.status_code, f"({r.json()['total_modules']} modules)")
        assert r.status_code == 200
        assert r.json()["total_modules"] == 6

        r = client.get("/api/v1/events")
        print("GET /api/v1/events ->", r.status_code, f"(total={r.json()['total']})")
        assert r.status_code == 200

        r = client.get("/api/v1/stats")
        print("GET /api/v1/stats ->", r.status_code, r.json())
        assert r.status_code == 200

    print("\nALL SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
