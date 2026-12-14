def test_index_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"AgriVision" in resp.data


def test_about_page(client):
    resp = client.get("/about")
    assert resp.status_code == 200
    assert "Plateforme d'intelligence agricole".encode("utf-8") in resp.data


def test_health_page(client):
    resp = client.get("/health")
    assert resp.status_code == 200


def test_predict_api(client):
    resp = client.post("/api/predict", json={"surface": 2, "pluie": 1200, "engrais": 200, "prix": 300})
    assert resp.status_code == 200
    data = resp.get_json()
    assert "rendement" in data
    assert "total" in data
    assert data["total"] == round(data["rendement"] * 2, 2)


def test_add_and_list_data(client):
    resp = client.post(
        "/add",
        data={
            "region": "Centre",
            "type_culture": "Maïs",
            "surface_ha": "2.5",
            "pluviometrie_mm": "1200",
            "engrais_kg": "250",
            "rendement_tonnes": "3.5",
            "prix_vente_fcfa": "300",
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200

    data_page = client.get("/data")
    assert data_page.status_code == 200
    assert "Maïs".encode("utf-8") in data_page.data


def test_main_pages(client):
    for path in ["/dashboard", "/conseils", "/calendar", "/interactive", "/data"]:
        resp = client.get(path)
        assert resp.status_code == 200, path


def test_api_endpoints(client):
    for path in ["/api/region-stats", "/api/culture-stats", "/api/trend", "/api/alerts"]:
        resp = client.get(path)
        assert resp.status_code == 200, path
        assert resp.is_json


def test_export_csv(client):
    resp = client.get("/export")
    assert resp.status_code == 200
    assert "text/csv" in resp.content_type
