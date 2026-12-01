"""FairLend Kenya (real-data version) - local server. Standard library only.
Run train.py first to create artifacts.json, then:  python server.py"""
import json, math, os
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ART = json.load(open(os.path.join(HERE, "artifacts.json")))
THR = ART["meta"]["threshold"]


def score(model, gender, age, county):
    """Logistic score from stored coefficients (reference age 18-25, reference county = first alphabetically)."""
    z = model["intercept"]
    for key in (f"age:{age}", f"county:{county}") + (("gender:Woman",) if gender == "Woman" else ()):
        z += model["coef"].get(key, 0.0)
    return 1 / (1 + math.exp(-z))


def decide(p):
    return "Approved" if p >= THR else "Declined"


class H(BaseHTTPRequestHandler):
    def send_json(self, obj, status=200):
        b = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/summary":
            return self.send_json(ART)
        if self.path in ("/", "/index.html"):
            try:
                b = open(os.path.join(HERE, "index.html"), "rb").read()
            except FileNotFoundError:
                return self.send_error(500, "Place index.html beside server.py")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            return self.wfile.write(b)
        self.send_error(404)

    def do_POST(self):
        if self.path != "/api/predict":
            return self.send_error(404)
        try:
            p = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            g, a, c = p["gender"], p["age"], p["county"]
            if g not in ("Woman", "Man") or a not in ART["meta"]["ages"] or c not in ART["meta"]["counties"]:
                raise ValueError("invalid input")
            m = ART["models"]
            pa, pb = score(m["with_gender"], g, a, c), score(m["without_gender"], g, a, c)
            flip = "Man" if g == "Woman" else "Woman"
            pf = score(m["with_gender"], flip, a, c)
            self.send_json({
                "with_gender": {"probability": pa, "decision": decide(pa)},
                "without_gender": {"probability": pb, "decision": decide(pb)},
                "flipped": {"gender": flip, "probability": pf, "decision": decide(pf)}})
        except Exception as e:
            self.send_json({"error": str(e)}, 400)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("FairLend Kenya: http://localhost:8000")
    HTTPServer(("127.0.0.1", 8000), H).serve_forever()
