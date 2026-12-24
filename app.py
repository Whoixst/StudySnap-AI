import json
import os
import re
import secrets
import sqlite3
import smtplib
import urllib.error
import urllib.request
from email.message import EmailMessage
from datetime import date, datetime, timedelta, timezone
from functools import wraps
from pathlib import Path

from flask import Flask, g, jsonify, render_template, request, session
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
DATABASE = Path(os.environ.get("DATABASE_PATH", BASE_DIR / "instance" / "studysnap.sqlite3"))
ALLOWED_EXTENSIONS = {"pdf", "txt"}
MAX_TEXT_LENGTH = 30_000

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
    MAX_CONTENT_LENGTH=10 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "false").lower() == "true",
)


def get_db():
    if "db" not in g:
        database_url = os.environ.get("DATABASE_URL", "")
        if database_url.startswith(("postgres://", "postgresql://")):
            import psycopg
            from psycopg.rows import dict_row

            g.db = PostgresConnection(psycopg.connect(database_url, row_factory=dict_row))
        else:
            DATABASE.parent.mkdir(parents=True, exist_ok=True)
            g.db = sqlite3.connect(DATABASE)
            g.db.row_factory = sqlite3.Row
            g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


class PostgresConnection:
    def __init__(self, connection):
        self.connection = connection

    def execute(self, query, params=()):
        return self.connection.execute(query.replace("?", "%s"), params)

    def executescript(self, script):
        for statement in script.split(";"):
            if statement.strip():
                self.connection.execute(statement)

    def commit(self):
        self.connection.commit()

    def close(self):
        self.connection.close()


@app.teardown_appcontext
def close_db(_error=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = get_db()
    schema = (
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY, email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL,
            name TEXT NOT NULL, plan TEXT NOT NULL DEFAULT 'free', created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            name TEXT NOT NULL, subject TEXT NOT NULL DEFAULT 'General', filename TEXT,
            content TEXT NOT NULL, summary TEXT, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            subject TEXT NOT NULL, topic TEXT NOT NULL, due_date TEXT NOT NULL,
            completed INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            title TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS activity (
            id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            action TEXT NOT NULL, detail TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS usage (
            id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            feature TEXT NOT NULL, created_at TEXT NOT NULL
        );
        """
    )
    if isinstance(db, PostgresConnection):
        schema = schema.replace("INTEGER PRIMARY KEY", "SERIAL PRIMARY KEY")
    db.executescript(schema)
    db.commit()


@app.before_request
def prepare_request():
    init_db()
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)


@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; "
        "script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'"
    )
    return response


def api_error(message, status=400):
    return jsonify({"error": message}), status


def login_required(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return api_error("Please sign in to continue.", 401)
        return fn(*args, **kwargs)
    return wrapped


@app.before_request
def validate_csrf():
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and request.path.startswith("/api/"):
        token = request.headers.get("X-CSRF-Token", "")
        if not token or not secrets.compare_digest(token, session.get("csrf_token", "")):
            return api_error("Your session has expired. Refresh the page and try again.", 403)


def current_user():
    return get_db().execute(
        "SELECT id, email, name, plan FROM users WHERE id = ?", (session["user_id"],)
    ).fetchone()


def log_activity(action, detail):
    db = get_db()
    db.execute("INSERT INTO activity (user_id, action, detail, created_at) VALUES (?, ?, ?, ?)",
               (session["user_id"], action, detail[:180], datetime.now(timezone.utc).isoformat()))
    db.commit()


def request_data():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def validate_text(text):
    if not isinstance(text, str) or not text.strip():
        return None
    if len(text) > MAX_TEXT_LENGTH:
        return None
    return text.strip()


def ai_request(prompt, system, max_tokens=1200):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("AI features need an OpenAI API key. Add OPENAI_API_KEY to your .env file.")
    body = json.dumps({
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "temperature": 0.4,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as response:
            payload = json.loads(response.read())
        return payload["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        app.logger.error("OpenAI request failed: HTTP %s %s", error.code, detail[:500])
        if error.code == 429:
            raise RuntimeError("The AI service is busy or its usage limit was reached. Try again later.")
        raise RuntimeError("The AI service couldn't complete that request. Please try again.")
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as error:
        app.logger.error("OpenAI request failed: %s", error)
        raise RuntimeError("Couldn't reach the AI service. Check your connection and try again.")


def check_usage(feature):
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("AI features need an OpenAI API key. Add OPENAI_API_KEY to your .env file.")
    user = current_user()
    limits = {"free": 15, "student": 300, "school": 1000}
    since = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    count = get_db().execute(
        "SELECT COUNT(*) AS n FROM usage WHERE user_id = ? AND created_at > ?",
        (user["id"], since),
    ).fetchone()["n"]
    if count >= limits.get(user["plan"], 15):
        raise RuntimeError("You've reached your daily AI request limit. Try again tomorrow or upgrade your plan.")
    db = get_db()
    db.execute("INSERT INTO usage (user_id, feature, created_at) VALUES (?, ?, ?)",
               (user["id"], feature, datetime.now(timezone.utc).isoformat()))
    db.commit()


def ai_response(feature, prompt, system, max_tokens=1200):
    try:
        check_usage(feature)
        answer = ai_request(prompt, system, max_tokens)
        return jsonify({"result": answer})
    except RuntimeError as error:
        return api_error(str(error), 503)


def user_document(doc_id):
    return get_db().execute(
        "SELECT * FROM documents WHERE id = ? AND user_id = ?",
        (doc_id, session["user_id"]),
    ).fetchone()


@app.route("/")
def home():
    return render_template("index.html")


@app.get("/api/session")
def get_session():
    user = current_user() if session.get("user_id") else None
    return jsonify({"user": dict(user) if user else None, "csrf_token": session["csrf_token"]})


@app.post("/api/register")
def register():
    data = request_data()
    name, email, password = data.get("name", ""), data.get("email", ""), data.get("password", "")
    if not all(isinstance(value, str) for value in (name, email, password)):
        return api_error("Please complete all fields.")
    name, email = name.strip()[:80], email.strip().lower()
    if not name or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return api_error("Enter your name and a valid email address.")
    if len(password) < 10 or len(password) > 128:
        return api_error("Your password must be between 10 and 128 characters.")
    db = get_db()
    try:
        cursor = db.execute(
            "INSERT INTO users (email, password_hash, name, created_at) VALUES (?, ?, ?, ?) RETURNING id",
            (email, generate_password_hash(password), name, datetime.now(timezone.utc).isoformat()),
        )
        user_id = cursor.fetchone()["id"]
        db.commit()
    except Exception as error:
        if not isinstance(error, sqlite3.IntegrityError):
            try:
                import psycopg
                is_duplicate = isinstance(error, psycopg.IntegrityError)
            except ImportError:
                is_duplicate = False
            if not is_duplicate:
                raise
        return api_error("An account with that email already exists.", 409)
    session.clear()
    session["user_id"] = user_id
    session["csrf_token"] = secrets.token_urlsafe(32)
    return jsonify({"user": dict(current_user()), "csrf_token": session["csrf_token"]}), 201


@app.post("/api/login")
def login():
    data = request_data()
    email, password = data.get("email", ""), data.get("password", "")
    if not isinstance(email, str) or not isinstance(password, str):
        return api_error("Enter your email and password.")
    user = get_db().execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    if not user or not check_password_hash(user["password_hash"], password):
        return api_error("Email or password is incorrect.", 401)
    session.clear()
    session["user_id"] = user["id"]
    session["csrf_token"] = secrets.token_urlsafe(32)
    return jsonify({"user": dict(current_user()), "csrf_token": session["csrf_token"]})


@app.post("/api/logout")
@login_required
def logout():
    session.clear()
    return jsonify({"ok": True})


@app.post("/api/password-reset")
def password_reset():
    email = request_data().get("email", "")
    if not isinstance(email, str) or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email.strip()):
        return api_error("Enter a valid email address.")
    required = ("SMTP_HOST", "SMTP_FROM")
    if any(not os.environ.get(key) for key in required):
        return api_error("Password reset email isn't configured. Please contact your workspace administrator.", 503)
    user = get_db().execute("SELECT email FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    if user:
        serializer = URLSafeTimedSerializer(app.config["SECRET_KEY"], salt="studysnap-password-reset")
        token = serializer.dumps(user["email"])
        public_base = os.environ.get("PUBLIC_BASE_URL", request.url_root).rstrip("/")
        link = f"{public_base}/?reset={token}"
        message = EmailMessage()
        message["Subject"] = "Reset your StudySnap AI password"
        message["From"] = os.environ["SMTP_FROM"]
        message["To"] = user["email"]
        message.set_content(
            "Use the secure link below to reset your StudySnap AI password. "
            "The link expires in 30 minutes.\n\n" + link
        )
        try:
            with smtplib.SMTP(os.environ["SMTP_HOST"], int(os.environ.get("SMTP_PORT", "587")), timeout=15) as smtp:
                smtp.ehlo()
                if os.environ.get("SMTP_TLS", "true").lower() == "true":
                    smtp.starttls()
                    smtp.ehlo()
                smtp_user = os.environ.get("SMTP_USER")
                if smtp_user:
                    smtp.login(smtp_user, os.environ.get("SMTP_PASSWORD", ""))
                smtp.send_message(message)
        except (OSError, smtplib.SMTPException, ValueError) as error:
            app.logger.error("Password reset email failed: %s", error)
            return jsonify({"message": "If an account exists for that email, a password reset link is on its way."})
    return jsonify({"message": "If an account exists for that email, a password reset link is on its way."})


@app.post("/api/password-reset/confirm")
def confirm_password_reset():
    data = request_data()
    token, password = data.get("token", ""), data.get("password", "")
    if not isinstance(token, str) or not isinstance(password, str):
        return api_error("This reset link is invalid or expired.", 400)
    if len(password) < 10 or len(password) > 128:
        return api_error("Your password must be between 10 and 128 characters.")
    serializer = URLSafeTimedSerializer(app.config["SECRET_KEY"], salt="studysnap-password-reset")
    try:
        email = serializer.loads(token, max_age=1800)
    except (BadSignature, SignatureExpired):
        return api_error("This reset link is invalid or expired. Request a new one.", 400)
    db = get_db()
    cursor = db.execute("UPDATE users SET password_hash = ? WHERE email = ?",
                        (generate_password_hash(password), email))
    db.commit()
    if not cursor.rowcount:
        return api_error("This reset link is invalid or expired. Request a new one.", 400)
    return jsonify({"message": "Your password has been reset. You can now log in."})


@app.get("/api/dashboard")
@login_required
def dashboard():
    db = get_db()
    uid = session["user_id"]
    docs = db.execute("SELECT COUNT(*) n FROM documents WHERE user_id = ?", (uid,)).fetchone()["n"]
    summaries = db.execute(
        "SELECT COUNT(*) n FROM documents WHERE user_id = ? AND summary IS NOT NULL", (uid,)
    ).fetchone()["n"]
    practiced = db.execute(
        "SELECT COUNT(*) n FROM usage WHERE user_id = ? AND feature IN ('questions', 'flashcards')", (uid,)
    ).fetchone()["n"]
    activity = db.execute(
        "SELECT action, detail, created_at FROM activity WHERE user_id = ? ORDER BY id DESC LIMIT 6", (uid,)
    ).fetchall()
    tasks = db.execute(
        "SELECT id, subject, topic, due_date, completed FROM tasks WHERE user_id = ? AND completed = 0 "
        "ORDER BY due_date LIMIT 4", (uid,)
    ).fetchall()
    return jsonify({"user": dict(current_user()), "stats": {
        "documents": docs, "summaries": summaries, "practiced": practiced,
    }, "activity": [dict(row) for row in activity], "tasks": [dict(row) for row in tasks]})


@app.post("/api/documents")
@login_required
def upload_document():
    upload = request.files.get("file")
    if not upload or not upload.filename:
        return api_error("Choose a PDF or TXT file to upload.")
    name = secure_filename(upload.filename)
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in ALLOWED_EXTENSIONS:
        return api_error("Only PDF and TXT files are supported.")
    raw = upload.read(10 * 1024 * 1024 + 1)
    if len(raw) > 10 * 1024 * 1024:
        return api_error("Files must be smaller than 10 MB.")
    try:
        if ext == "txt":
            content = raw.decode("utf-8-sig")
        else:
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(raw))
            if len(reader.pages) > 100:
                return api_error("PDFs can contain up to 100 pages.")
            content = "\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        return api_error("PDF support isn't installed. Install the project requirements and retry.", 503)
    except Exception as error:
        app.logger.info("Document parsing failed: %s", error)
        return api_error("We couldn't read that file. Check that it is a valid, text-based PDF or UTF-8 TXT.")
    content = content.strip()
    if not content:
        return api_error("No readable text was found in this file.")
    if len(content) > MAX_TEXT_LENGTH:
        content = content[:MAX_TEXT_LENGTH]
    data_subject = request.form.get("subject", "General").strip()[:80] or "General"
    cursor = get_db().execute(
        "INSERT INTO documents (user_id, name, subject, filename, content, created_at) VALUES (?, ?, ?, ?, ?, ?) RETURNING id",
        (session["user_id"], Path(name).stem[:120], data_subject, name, content,
         datetime.now(timezone.utc).isoformat()),
    )
    document_id = cursor.fetchone()["id"]
    get_db().commit()
    log_activity("Uploaded document", Path(name).stem)
    return jsonify({"id": document_id, "name": Path(name).stem, "subject": data_subject}), 201


@app.get("/api/documents")
@login_required
def list_documents():
    q = request.args.get("q", "").strip()[:100]
    rows = get_db().execute(
        "SELECT id, name, subject, filename, summary, created_at FROM documents WHERE user_id = ? "
        "AND (name LIKE ? OR subject LIKE ?) ORDER BY id DESC",
        (session["user_id"], f"%{q}%", f"%{q}%"),
    ).fetchall()
    return jsonify({"documents": [dict(row) for row in rows]})


@app.patch("/api/documents/<int:doc_id>")
@login_required
def rename_document(doc_id):
    data = request_data()
    name = data.get("name", "")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 120:
        return api_error("Document names must be between 1 and 120 characters.")
    db = get_db()
    cursor = db.execute("UPDATE documents SET name = ? WHERE id = ? AND user_id = ?",
                        (name.strip(), doc_id, session["user_id"]))
    db.commit()
    if not cursor.rowcount:
        return api_error("Document not found.", 404)
    return jsonify({"ok": True})


@app.delete("/api/documents/<int:doc_id>")
@login_required
def delete_document(doc_id):
    db = get_db()
    cursor = db.execute("DELETE FROM documents WHERE id = ? AND user_id = ?",
                        (doc_id, session["user_id"]))
    db.commit()
    if not cursor.rowcount:
        return api_error("Document not found.", 404)
    return jsonify({"ok": True})


@app.get("/api/documents/<int:doc_id>")
@login_required
def get_document(doc_id):
    doc = user_document(doc_id)
    if not doc:
        return api_error("Document not found.", 404)
    return jsonify({"id": doc["id"], "name": doc["name"], "subject": doc["subject"],
                    "content": doc["content"], "summary": doc["summary"]})


@app.post("/api/summarize")
@login_required
def summarize():
    data = request_data()
    doc_id = data.get("document_id")
    if doc_id:
        doc = user_document(doc_id)
        if not doc:
            return api_error("Document not found.", 404)
        text = doc["content"]
    else:
        text = validate_text(data.get("text"))
    if not text:
        return api_error(f"Paste study material (up to {MAX_TEXT_LENGTH:,} characters) or choose a document.")
    style = data.get("style", "short")
    instructions = {
        "short": "Write a concise, accurate study summary in plain language.",
        "detailed": "Write a detailed, structured study summary with headings and explanations.",
        "notes": "Turn the source into clear point-wise revision notes. Use headings and bullets.",
        "concepts": "Identify the most important concepts and define each clearly.",
    }
    if not isinstance(style, str) or style not in instructions:
        return api_error("Choose a valid summary style.")
    try:
        check_usage("summaries")
        result = ai_request(text, instructions[style] + " Use only facts from the source.", 1600)
    except RuntimeError as error:
        return api_error(str(error), 503)
    if doc_id:
        get_db().execute("UPDATE documents SET summary = ? WHERE id = ? AND user_id = ?",
                         (result, doc_id, session["user_id"]))
        get_db().commit()
    else:
        now = datetime.now(timezone.utc).isoformat()
        title = "Study notes · " + datetime.now().strftime("%b %d")
        get_db().execute(
            "INSERT INTO documents (user_id, name, subject, content, summary, created_at) "
            "VALUES (?, ?, 'General', ?, ?, ?)",
            (session["user_id"], title, text, result, now),
        )
        get_db().commit()
    log_activity("Generated summary", style.capitalize() + " summary")
    return jsonify({"result": result})


def generate_structured(feature, data):
    text = validate_text(data.get("text"))
    doc_id = data.get("document_id")
    if doc_id:
        doc = user_document(doc_id)
        if not doc:
            return api_error("Document not found.", 404)
        text = doc["content"]
    if not text:
        return api_error(f"Add study material (up to {MAX_TEXT_LENGTH:,} characters).")
    try:
        count = int(data.get("count", 5))
    except (ValueError, TypeError):
        return api_error("Choose between 5 and 20 items.")
    if count < 5 or count > 20:
        return api_error("Choose between 5 and 20 items.")
    if feature == "questions":
        kind = data.get("kind", "multiple_choice")
        kinds = {"multiple_choice", "fill_blank", "true_false", "short_answer", "long_answer"}
        if not isinstance(kind, str) or kind not in kinds:
            return api_error("Choose a valid question type.")
        spec = ("Create exactly %s study questions of type %s. Return ONLY a JSON array of objects "
                'with keys "question", "answer", and "explanation". For multiple choice, also include '
                '"options" (four strings) and "correct_index" (0-3). For true/false include '
                '"options":["True","False"] and "correct_index" (0 or 1).') % (count, kind)
    else:
        spec = ('Create exactly %s useful study flashcards. Return ONLY a JSON array of objects with '
                'keys "question" and "answer".') % count
    try:
        check_usage(feature)
        raw = ai_request(text, spec + " Ground every item in the supplied material.", 2500)
        items = json.loads(raw)
        if not isinstance(items, list) or len(items) != count or any(not isinstance(i, dict) for i in items):
            raise ValueError("Invalid result shape")
        for item in items:
            if not isinstance(item.get("question"), str) or not isinstance(item.get("answer"), str):
                raise ValueError("Invalid result fields")
            if feature == "questions" and kind in {"multiple_choice", "true_false"}:
                options = item.get("options")
                correct_index = item.get("correct_index")
                if (not isinstance(options, list) or not all(isinstance(option, str) for option in options)
                        or len(options) != (2 if kind == "true_false" else 4)
                        or not isinstance(correct_index, int) or not 0 <= correct_index < len(options)):
                    raise ValueError("Invalid answer options")
    except RuntimeError as error:
        return api_error(str(error), 503)
    except (json.JSONDecodeError, ValueError):
        return api_error("The AI returned an invalid result. Please try again.", 502)
    log_activity("Practiced questions" if feature == "questions" else "Generated flashcards",
                 f"{count} {feature}")
    return jsonify({"items": items})


@app.post("/api/questions")
@login_required
def questions():
    return generate_structured("questions", request_data())


@app.post("/api/flashcards")
@login_required
def flashcards():
    return generate_structured("flashcards", request_data())


@app.post("/api/ask")
@login_required
def ask_ai():
    data = request_data()
    prompt = validate_text(data.get("message"))
    if not prompt:
        return api_error("Write a question (up to 30,000 characters).")
    cid = data.get("conversation_id")
    db = get_db()
    if cid:
        convo = db.execute("SELECT id FROM conversations WHERE id = ? AND user_id = ?",
                           (cid, session["user_id"])).fetchone()
        if not convo:
            return api_error("Conversation not found.", 404)
    else:
        title = prompt[:70] + ("…" if len(prompt) > 70 else "")
        cid = db.execute("INSERT INTO conversations (user_id, title, created_at) VALUES (?, ?, ?) RETURNING id",
                         (session["user_id"], title, datetime.now(timezone.utc).isoformat())).fetchone()["id"]
        db.commit()
    history = db.execute("SELECT role, content FROM messages WHERE conversation_id = ? "
                         "ORDER BY id DESC LIMIT 8", (cid,)).fetchall()
    context = "\n".join(f"{row['role']}: {row['content']}" for row in reversed(history))
    prompt_with_context = (f"Recent conversation:\n{context}\n\n" if context else "") + prompt
    try:
        check_usage("ask")
        answer = ai_request(prompt_with_context,
                            "You are StudySnap, a patient academic tutor. Explain clearly, step by step "
                            "when useful. Be accurate, encourage learning, and acknowledge uncertainty.", 1500)
    except RuntimeError as error:
        return api_error(str(error), 503)
    now = datetime.now(timezone.utc).isoformat()
    db.execute("INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
               (cid, prompt, now))
    db.execute("INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
               (cid, answer, now))
    db.commit()
    log_activity("Asked StudySnap", prompt[:90])
    return jsonify({"answer": answer, "conversation_id": cid})


@app.get("/api/conversations")
@login_required
def conversations():
    rows = get_db().execute("SELECT id, title, created_at FROM conversations WHERE user_id = ? "
                            "ORDER BY id DESC LIMIT 30", (session["user_id"],)).fetchall()
    return jsonify({"conversations": [dict(row) for row in rows]})


@app.get("/api/conversations/<int:cid>")
@login_required
def conversation_detail(cid):
    db = get_db()
    if not db.execute("SELECT id FROM conversations WHERE id = ? AND user_id = ?",
                      (cid, session["user_id"])).fetchone():
        return api_error("Conversation not found.", 404)
    rows = db.execute("SELECT role, content, created_at FROM messages WHERE conversation_id = ? "
                      "ORDER BY id", (cid,)).fetchall()
    return jsonify({"messages": [dict(row) for row in rows]})


@app.get("/api/tasks")
@login_required
def list_tasks():
    rows = get_db().execute("SELECT * FROM tasks WHERE user_id = ? ORDER BY completed, due_date",
                            (session["user_id"],)).fetchall()
    return jsonify({"tasks": [dict(row) for row in rows]})


@app.post("/api/tasks")
@login_required
def create_task():
    data = request_data()
    subject, topic, due_date = data.get("subject", ""), data.get("topic", ""), data.get("due_date", "")
    if not all(isinstance(v, str) for v in (subject, topic, due_date)):
        return api_error("Complete the subject, topic, and due date.")
    try:
        parsed_date = date.fromisoformat(due_date)
    except ValueError:
        return api_error("Enter a valid due date.")
    subject, topic = subject.strip(), topic.strip()
    if not subject or not topic or len(subject) > 80 or len(topic) > 180:
        return api_error("Subjects and topics are required (up to 80 and 180 characters).")
    cursor = get_db().execute("INSERT INTO tasks (user_id, subject, topic, due_date, created_at) "
                              "VALUES (?, ?, ?, ?, ?) RETURNING id",
                              (session["user_id"], subject, topic, parsed_date.isoformat(),
                               datetime.now(timezone.utc).isoformat()))
    task_id = cursor.fetchone()["id"]
    get_db().commit()
    log_activity("Planned a study session", f"{subject}: {topic}")
    return jsonify({"id": task_id}), 201


@app.patch("/api/tasks/<int:task_id>")
@login_required
def toggle_task(task_id):
    data = request_data()
    if not isinstance(data.get("completed"), bool):
        return api_error("Choose a valid task status.")
    cursor = get_db().execute("UPDATE tasks SET completed = ? WHERE id = ? AND user_id = ?",
                              (int(data["completed"]), task_id, session["user_id"]))
    get_db().commit()
    if not cursor.rowcount:
        return api_error("Task not found.", 404)
    return jsonify({"ok": True})


@app.delete("/api/tasks/<int:task_id>")
@login_required
def delete_task(task_id):
    cursor = get_db().execute("DELETE FROM tasks WHERE id = ? AND user_id = ?",
                              (task_id, session["user_id"]))
    get_db().commit()
    if not cursor.rowcount:
        return api_error("Task not found.", 404)
    return jsonify({"ok": True})


@app.get("/api/settings")
@login_required
def settings():
    return jsonify({"user": dict(current_user())})


@app.patch("/api/settings")
@login_required
def update_settings():
    data = request_data()
    name = data.get("name", "")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
        return api_error("Your name must be between 1 and 80 characters.")
    get_db().execute("UPDATE users SET name = ? WHERE id = ?",
                     (name.strip(), session["user_id"]))
    get_db().commit()
    return jsonify({"user": dict(current_user())})


@app.errorhandler(413)
def too_large(_error):
    return api_error("That upload is too large. Files must be smaller than 10 MB.", 413)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
