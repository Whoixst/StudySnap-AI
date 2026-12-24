import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app as studysnap
from itsdangerous import URLSafeTimedSerializer


class StudySnapTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_before = studysnap.DATABASE
        studysnap.DATABASE = Path(self.temp_dir.name) / "test.sqlite3"
        studysnap.app.config.update(TESTING=True, SECRET_KEY="test-secret-key-for-session-signing")
        self.client = studysnap.app.test_client()
        response = self.client.get("/api/session")
        self.csrf = response.json["csrf_token"]

    def tearDown(self):
        studysnap.DATABASE = self.database_before
        self.temp_dir.cleanup()

    def post(self, path, json=None, **kwargs):
        response = self.client.post(path, json=json, headers={"X-CSRF-Token": self.csrf}, **kwargs)
        if response.is_json and response.json.get("csrf_token"):
            self.csrf = response.json["csrf_token"]
        return response

    def register(self, email="learner@example.com"):
        return self.post("/api/register", json={
            "name": "Learner", "email": email, "password": "a-secure-password",
        })

    def test_registration_and_login_use_authenticated_session(self):
        response = self.register()
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json["user"]["email"], "learner@example.com")
        self.assertNotIn("password_hash", response.json["user"])
        self.assertEqual(self.client.get("/api/dashboard").status_code, 200)

        self.post("/api/logout")
        self.assertEqual(self.client.get("/api/dashboard").status_code, 401)
        self.csrf = self.client.get("/api/session").json["csrf_token"]
        response = self.post("/api/login", json={
            "email": "learner@example.com", "password": "a-secure-password",
        })
        self.assertEqual(response.status_code, 200)

    def test_document_access_is_scoped_to_the_signed_in_user(self):
        self.assertEqual(self.register().status_code, 201)
        upload = self.post("/api/documents", data={
            "file": (io.BytesIO(b"Cell structure and cell functions."), "biology.txt"),
            "subject": "Biology",
        }, content_type="multipart/form-data")
        self.assertEqual(upload.status_code, 201)
        document_id = upload.json["id"]
        self.post("/api/logout")
        self.csrf = self.client.get("/api/session").json["csrf_token"]
        self.assertEqual(self.register("other@example.com").status_code, 201)
        self.assertEqual(self.client.get(f"/api/documents/{document_id}").status_code, 404)
        self.assertEqual(self.client.delete(f"/api/documents/{document_id}",
                                            headers={"X-CSRF-Token": self.csrf}).status_code, 404)

    def test_planner_and_ai_setup_error(self):
        self.assertEqual(self.register().status_code, 201)
        task = self.post("/api/tasks", json={
            "subject": "Biology", "topic": "Review cells", "due_date": "2030-01-01",
        })
        self.assertEqual(task.status_code, 201)
        self.assertEqual(len(self.client.get("/api/tasks").json["tasks"]), 1)
        with patch.dict(os.environ):
            os.environ.pop("OPENAI_API_KEY", None)
            response = self.post("/api/summarize", json={"text": "Cells contain organelles."})
        self.assertEqual(response.status_code, 503)
        self.assertIn("OpenAI API key", response.json["error"])

    def test_summary_is_persisted_and_reset_token_changes_password(self):
        self.assertEqual(self.register().status_code, 201)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "configured-for-test"}):
            with patch.object(studysnap, "ai_request", return_value="A concise study summary."):
                response = self.post("/api/summarize", json={
                    "text": "Cells are the basic unit of life.", "style": "short",
                })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["result"], "A concise study summary.")
        documents = self.client.get("/api/documents").json["documents"]
        self.assertEqual(documents[0]["summary"], "A concise study summary.")

        token = URLSafeTimedSerializer(
            studysnap.app.config["SECRET_KEY"], salt="studysnap-password-reset"
        ).dumps("learner@example.com")
        response = self.post("/api/password-reset/confirm", json={
            "token": token, "password": "another-secure-password",
        })
        self.assertEqual(response.status_code, 200)
        self.post("/api/logout")
        self.csrf = self.client.get("/api/session").json["csrf_token"]
        response = self.post("/api/login", json={
            "email": "learner@example.com", "password": "another-secure-password",
        })
        self.assertEqual(response.status_code, 200)

    def test_mutating_requests_require_csrf(self):
        response = self.client.post("/api/register", json={
            "name": "Learner", "email": "learner@example.com", "password": "a-secure-password",
        })
        self.assertEqual(response.status_code, 403)

    def test_landing_page_and_static_assets_load(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Your personal AI", page.data)
        app_js = self.client.get("/static/app.js")
        style = self.client.get("/static/style.css")
        self.assertEqual(app_js.status_code, 200)
        self.assertEqual(style.status_code, 200)
        app_js.close()
        style.close()


if __name__ == "__main__":
    unittest.main()
