"""Patient Segmentation System. Run: pip install flask scikit-learn && python app.py"""
import math, os, random, secrets, sqlite3
from functools import wraps
from flask import Flask, abort, flash, g, jsonify, redirect, render_template, request, session, url_for
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from werkzeug.security import check_password_hash, generate_password_hash

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "db.sqlite")
app = Flask(__name__)
app.config.update(SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
                  SESSION_COOKIE_SAMESITE="Lax")

def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(_):
    if "db" in g:
        g.pop("db").close()

def init_db():
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, password TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS patients(id INTEGER PRIMARY KEY, name TEXT NOT NULL, age INTEGER NOT NULL,
        visits INTEGER NOT NULL, cost REAL NOT NULL);""")
    if not con.execute("SELECT 1 FROM patients").fetchone():
        r = random.Random(42)
        groups = [((18, 35), (1, 4), (200, 900)), ((36, 58), (5, 11), (900, 2200)), ((60, 85), (10, 22), (2000, 4500))]
        rows = [(f"Sample Patient {i+1:02}", r.randint(*a), r.randint(*v), r.randint(*c))
                for i, (a, v, c) in enumerate(groups[n % 3] for n in range(60))]
        con.executemany("INSERT INTO patients(name,age,visits,cost) VALUES(?,?,?,?)", rows)
    con.commit()
    con.close()

def segment():
    """Return (patients with cluster numbers, cluster statistics)."""
    rows = [dict(r, cluster=None) for r in db().execute("SELECT * FROM patients ORDER BY id")]
    X = [[r["age"], r["visits"], r["cost"]] for r in rows]
    if len({tuple(x) for x in X}) < 3:
        return rows, []
    labels = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(StandardScaler().fit_transform(X))
    # Number clusters by average cost so the numbering stays predictable.
    mean = lambda items, key: sum(i[key] for i in items) / len(items)
    order = sorted(range(3), key=lambda k: mean([r for r, l in zip(rows, labels) if l == k], "cost"))
    for r, l in zip(rows, labels):
        r["cluster"] = order.index(l) + 1
    stats = []
    for n in (1, 2, 3):
        members = [r for r in rows if r["cluster"] == n]
        s = {"cluster": n, "count": len(members), "share": 100 * len(members) / len(rows)}
        traits = []
        for key, label in (("age", "age"), ("visits", "visit frequency"), ("cost", "consultation cost")):
            s[key] = mean(members, key)
            overall = mean(rows, key)
            diff = (s[key] - overall) / overall if overall else 0
            word = "Higher" if diff > .15 else "Lower" if diff < -.15 else "Near-average"
            traits.append(f"{word} {label}")
        s["traits"] = traits
        stats.append(s)
    return rows, stats

def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user" not in session:
            flash("Log in to continue.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped

@app.before_request
def csrf_protect():
    session.setdefault("csrf", secrets.token_hex(16))
    if request.method == "POST":
        sent = request.form.get("csrf") or request.headers.get("X-CSRF-Token", "")
        if not secrets.compare_digest(sent.encode(), session["csrf"].encode()):
            abort(400, "Your form expired. Reload the page and try again.")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("username", "").strip().lower()
        pw = request.form.get("password", "")
        if not 3 <= len(name) <= 30 or not name.replace("_", "").isalnum():
            flash("Username must be 3–30 letters, numbers or underscores.", "danger")
        elif len(pw) < 8:
            flash("Password must be at least 8 characters.", "danger")
        elif pw != request.form.get("confirm"):
            flash("Passwords do not match.", "danger")
        else:
            try:
                db().execute("INSERT INTO users(username,password) VALUES(?,?)", (name, generate_password_hash(pw)))
                db().commit()
                flash("Account created. You can log in now.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That username is taken.", "danger")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        name = request.form.get("username", "").strip().lower()
        user = db().execute("SELECT * FROM users WHERE username=?", (name,)).fetchone()
        if user and check_password_hash(user["password"], request.form.get("password", "")):
            session.clear()
            session["user"] = user["username"]
            return redirect(url_for("dashboard"))
        flash("Incorrect username or password.", "danger")
    return render_template("login.html")

@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You have logged out.", "success")
    return redirect(url_for("index"))

@app.route("/dashboard")
@login_required
def dashboard():
    rows, stats = segment()
    return render_template("dashboard.html", total=len(rows), stats=stats)

@app.route("/segmentation")
@login_required
def segmentation():
    rows, stats = segment()
    return render_template("segmentation.html", patients=rows, stats=stats)

def validate(form):
    data = {k: form.get(k, "").strip() for k in ("name", "age", "visits", "cost")}
    errors = []
    if not 1 <= len(data["name"]) <= 80:
        errors.append("Enter a name of up to 80 characters.")
    for key, cast, high, label in (("age", int, 120, "Age"), ("visits", int, 365, "Visit frequency"),
                                   ("cost", float, 1_000_000, "Consultation cost")):
        try:
            value = cast(data[key])
            if not (math.isfinite(value) and 0 <= value <= high):
                raise ValueError
            data[key] = value
        except (ValueError, OverflowError):
            kind = "a whole number" if cast is int else "a number"
            errors.append(f"{label} must be {kind} from 0 to {high:,}.")
    return data, errors

@app.route("/patients/add", methods=["GET", "POST"])
@app.route("/patients/<int:pid>/edit", methods=["GET", "POST"])
@login_required
def add_patient(pid=None):
    patient = {}
    if pid is not None:
        patient = db().execute("SELECT * FROM patients WHERE id=?", (pid,)).fetchone() or abort(404)
    if request.method == "POST":
        patient, errors = validate(request.form)
        if not errors:
            values = (patient["name"], patient["age"], patient["visits"], patient["cost"])
            if pid is None:
                db().execute("INSERT INTO patients(name,age,visits,cost) VALUES(?,?,?,?)", values)
            else:
                db().execute("UPDATE patients SET name=?,age=?,visits=?,cost=? WHERE id=?", values + (pid,))
            db().commit()
            flash("Patient saved.", "success")
            return redirect(url_for("view_patients"))
        for e in errors:
            flash(e, "danger")
    return render_template("add_patient.html", p=patient, editing=pid is not None)

@app.route("/patients")
@login_required
def view_patients():
    rows, _ = segment()
    q = request.args.get("q", "").strip().lower()
    if q:
        rows = [r for r in rows if q in r["name"].lower() or q == str(r["id"])]
    for arg, key, is_min in (("min_age", "age", True), ("max_age", "age", False), ("min_visits", "visits", True),
                             ("max_visits", "visits", False), ("min_cost", "cost", True), ("max_cost", "cost", False)):
        limit = request.args.get(arg, type=float)
        if limit is not None:
            rows = [r for r in rows if (r[key] >= limit if is_min else r[key] <= limit)]
    cluster = request.args.get("cluster", type=int)
    if cluster:
        rows = [r for r in rows if r["cluster"] == cluster]
    return render_template("view_patients.html", patients=rows)

@app.route("/patients/<int:pid>/delete", methods=["POST"])
@login_required
def delete_patient(pid):
    if not db().execute("DELETE FROM patients WHERE id=?", (pid,)).rowcount:
        abort(404)
    db().commit()
    flash("Patient deleted.", "success")
    return redirect(url_for("view_patients"))

ANSWERS = [
    (("diagnos", "treat", "symptom", "medicine", "disease", "pain"),
     "I can't give medical advice. Clusters are not diagnoses or treatment recommendations. Please ask a clinician; in an emergency, call your local emergency number."),
    (("add", "new patient"), "Open Add patient, enter name, age, visits and cost, then save."),
    (("edit", "update", "delete", "remove", "search", "filter", "record", "view"),
     "Open Patients to search and filter. Each row has Edit and Delete buttons."),
    (("feature", "input", "scaling", "scale"),
     "The model uses age, visit frequency and consultation cost. They are standardised so cost doesn't dominate."),
    (("segment", "cluster", "k-means", "kmeans"),
     "Segmentation groups similar records. K-Means splits them into 3 clusters by closeness. See the Segments page."),
    (("chart", "graph", "dashboard", "statistic"), "The Dashboard shows totals and charts; Segments shows plots and averages."),
    (("login", "log in", "register", "account", "password", "logout"),
     "Use Register to create an account, then Login. Logout is in the top menu."),
    (("about", "app", "system", "what is this"), "This app groups patient records into 3 segments. It uses synthetic demo data."),
    (("hello", "hi", "hey"), "Hello. Ask me about segmentation, patient records or finding a page."),
]

@app.route("/chatbot", methods=["GET", "POST"])
def chatbot():
    if request.method == "GET":
        return render_template("chatbot.html")
    data = request.get_json(silent=True)
    text = str(data.get("message", "") if isinstance(data, dict) else "")[:300].lower()
    words = f" {''.join(c if c.isalnum() or c == '-' else ' ' for c in text)}"
    # Match at the start of a word, so "this" doesn't count as "hi".
    reply = next((a for keys, a in ANSWERS
                  if any(f" {k} " in f"{words} " if len(k) < 4 else f" {k}" in words for k in keys)),
                 "I can help with segmentation, adding or finding patients, charts and accounts.")
    return jsonify(reply=reply)

@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(405)
@app.errorhandler(500)
def error_page(e):
    return render_template("index.html", error=e), e.code

init_db()

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")