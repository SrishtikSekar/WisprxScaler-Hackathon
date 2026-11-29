"""Run after starting the local API. Uses fictional complaint data only."""
import json
from pathlib import Path

import httpx


def main():
    sample = json.loads(Path(__file__).with_name("sample_grievances.json").read_text())[0]
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=90) as client:
        response = client.post("/v1/sessions", json={"language": "en"})
        response.raise_for_status()
        session = response.json()
        client.headers["Authorization"] = "Bearer " + session["access_token"]
        session_url = "/v1/sessions/" + session["id"]
        response = client.put(session_url + "/draft", json={"expected_revision": 0, "draft": sample})
        response.raise_for_status()
        draft = response.json()
        assert draft["state"] == "ready"
        print("Fictional confirmation summary:")
        print(json.dumps(draft["confirmation_summary"], ensure_ascii=False, indent=2))
        # Explicit programmatic confirmation of this known fictional demo fixture.
        confirmation = {"expected_revision": draft["revision"], "confirmed": True, "consent_to_store": True}
        response = client.post(session_url + "/submit", json=confirmation)
        response.raise_for_status()
        grievance = response.json()
        repeated = client.post(session_url + "/submit", json=confirmation)
        repeated.raise_for_status()
        assert repeated.json()["tracking_id"] == grievance["tracking_id"]
        response = client.get("/v1/grievances/" + grievance["tracking_id"])
        response.raise_for_status()
        assert response.json()["status"] == "registered"
        print("Simulated filing verified:", grievance["tracking_id"], response.json()["status"])


if __name__ == "__main__":
    main()
