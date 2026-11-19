"""Compare task-detection question designs against TypeSafe Jev, saving each request payload and response.

Usage: TYPESAFE_API_KEY=... python3 -I scripts/jev_detection_probe.py <outdir> [tune|holdout]
       (ONLY_B2=1 runs just B2, the shape LambdaRLM.detectTask sends.)

  A  the original detectTask: empty state, request + preview pasted into one prompt-style question, bare option names
  B  request and preview as named state fields, one plain question, each option described (the @doc on TaskType)
  B2 B as kyo-ai's Decider puts it on the wire: the state JSON serialized into one user turn of a chat log
  C  one yes/no question per task type over B's state, highest probability wins

Each case runs one request per variant (A+B+C: 3 per case). DESC must match the @doc texts on TaskType in Combinators.scala.
"""
import json, os, sys, urllib.request

KEY = os.environ.get("TYPESAFE_API_KEY") or open(os.path.expanduser("~/.config/typesafe/key")).read().strip()
URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-latest"
OUT = sys.argv[1]
SET = sys.argv[2] if len(sys.argv) > 2 else "tune"

LOG = "\n".join(
    f"2026-11-0{1 + i % 9} 10:{i:02d}:00 {['INFO','WARN','ERROR','INFO'][i % 4]} svc-{i % 5} "
    f"{['request handled in 12ms','cache miss for user 4411','db timeout after 3000ms','heartbeat ok'][i % 4]} from 10.0.{i % 7}.{i}"
    for i in range(20))[:500]
REVIEWS = "\n".join(f"Review {i}: {t}" for i, t in enumerate([
    "Arrived late and the box was crushed.", "Great blender, very quiet.", "It works. Nothing special.",
    "Customer support never replied to my emails.", "Exactly as described, would buy again.",
    "The lid cracked after a week.", "Shipping took 3 weeks but the product is fine."]))[:500]
USERS = "\n".join(f"{n}, age {a}, lives in {c}, joined {y}" for n, a, c, y in [
    ("Asha", 31, "Pune", 2019), ("Ben", 44, "Leeds", 2021), ("Chen", 29, "Pune", 2020), ("Dara", 52, "Austin", 2018),
    ("Eli", 38, "Leeds", 2022), ("Farah", 27, "Lyon", 2023), ("Gus", 61, "Austin", 2017), ("Hana", 35, "Osaka", 2020)])[:500]
STAFF = "\n".join(f"{n} | role: {r} | reports to: {m} | department: {d}" for n, r, m, d in [
    ("Alice", "engineer", "Bob", "Platform"), ("Bob", "eng manager", "Carol", "Platform"), ("Carol", "director", "Dev", "Infrastructure"),
    ("Dev", "VP", "Erin", "Operations"), ("Erin", "CTO", "-", "Executive"), ("Frank", "designer", "Gina", "Product")])[:500]
CONTRACT = ("MASTER SERVICES AGREEMENT\nThis Agreement is entered into as of March 3, 2026 by and between Northwind Ltd "
            "(\"Supplier\") and Contoso GmbH (\"Customer\").\n1. Definitions. \"Services\" means the managed hosting services described "
            "in Schedule A. \"Fees\" means the amounts set out in Schedule B.\n2. Term. This Agreement commences on the Effective Date "
            "and continues for thirty-six (36) months unless terminated earlier under Section 11.\n3. Payment. Customer shall pay "
            "undisputed invoices within thirty (30) days.")[:500]
CHAT = "\n".join(f"[{s}] {m}" for s, m in [
    ("agent", "Hi, thanks for contacting support. How can I help?"), ("customer", "My order #5521 never arrived."),
    ("agent", "Sorry about that. Let me check the tracking."), ("customer", "It says delivered but I have nothing."),
    ("agent", "I've opened a claim with the courier."), ("customer", "How long will that take?")])[:500]
INTERVIEWS = ("Interview 1 (nurse, 12 yrs): The night shift handover is where things get lost. We write notes but nobody reads them...\n"
              "Interview 2 (ward manager): Staffing is the biggest issue; we rely on agency nurses who don't know the systems...\n"
              "Interview 3 (junior doctor): I spend more time on the EHR than with patients. The alerts fire constantly...")[:500]

# (id, request, document preview, expected TaskType)
TUNE = [
    ("search-log",   "What is the vault access code mentioned in this log?", LOG, "Search"),
    ("agg-count",    "How many ERROR lines are in this log?", LOG, "Aggregate"),
    ("summ-log",     "Summarise what happened in this log.", LOG, "Summarise"),
    ("classify",     "Label each review as positive, negative or neutral.", REVIEWS, "Classify"),
    ("pairwise",     "Which pairs of users live in the same city?", USERS, "Pairwise"),
    ("multihop",     "Which department does Alice's manager's manager work in?", STAFF, "MultiHop"),
    ("search-hard",  "Who signed this contract on behalf of the Customer?", CONTRACT, "Search"),
    ("agg-collect",  "List every distinct IP address that appears in this log.", LOG, "Aggregate"),
]
HOLDOUT = [
    ("search-chat",  "Did the customer give an order number? If so, what is it?", CHAT, "Search"),
    ("summ-themes",  "What are the main themes across these interviews?", INTERVIEWS, "Summarise"),
    ("agg-reviews",  "How many reviews complain about shipping?", REVIEWS, "Aggregate"),
    ("classify-chat","Tag each message in this transcript as a question, a complaint or neither.", CHAT, "Classify"),
    ("pair-reviews", "Which reviews contradict each other?", REVIEWS, "Pairwise"),
    ("multihop-con", "When does this agreement end, given its start date and term?", CONTRACT, "MultiHop"),
]
CASES = TUNE if SET == "tune" else HOLDOUT
TYPES = ["Search", "Classify", "Aggregate", "Pairwise", "Summarise", "MultiHop"]

# Variant B/C option descriptions: what each kind of work is, written as the situation it covers.
DESC = {
    "Search":    "The request asks for one specific fact, value or passage that appears somewhere in the document.",
    "Classify":  "The request asks for a label on each item in the document, item by item.",
    "Aggregate": "The request asks for a count, total or list gathered from across the whole document.",
    "Pairwise":  "The request asks about relationships between pairs of items in the document, such as matches or conflicts.",
    "Summarise": "The request asks for a summary or overview of the document's content as a whole.",
    "MultiHop":  "The request needs several facts from the document combined in a chain, where one fact leads to the next.",
}

def variant_a(req, doc):  # what LambdaRLM.detectTask sends today: no state, everything in the question, bare option names
    q = ("Classify the task type for this long-context reasoning request.\n\n" + f"Task context: {req}\n\n"
         + f"Document preview (first 500 chars):\n{doc}")
    return "", {"q1": {"type": "choice", "instructions": q, "criteria": {t: t for t in TYPES}}}

def state(req, doc):
    return {"request": req, "document_start": doc,
            "note": "`document_start` is the first 500 characters of a much longer document that `request` is about."}

def variant_b(req, doc):  # state in named fields, plain question, described options
    return state(req, doc), {"q1": {"type": "choice", "instructions": "What kind of work does `request` ask for?",
                                    "criteria": DESC}}

def variant_b2(req, doc):  # B as kyo-ai's Decider sends it: context JSON serialized into one user turn of a chat log
    st, qs = variant_b(req, doc)
    return [{"role": "user", "content": json.dumps(st, separators=(",", ":"))}], qs

def variant_c(req, doc):  # one noul per kind, same state; code decides
    qs = {f"q{i + 1}": {"type": "noul", "instructions": f"Does `request` ask for this: {DESC[t][len('The request asks for '):] if DESC[t].startswith('The request asks for ') else DESC[t]}"}
          for i, t in enumerate(TYPES)}
    return state(req, doc), qs

def post(payload):
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), method="POST",
                                 headers={"content-type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)

os.makedirs(OUT, exist_ok=True)
score = {}
for cid, req, doc, want in CASES:
    for name, fn in ([("B2", variant_b2)] if os.environ.get("ONLY_B2") else [("A", variant_a), ("B", variant_b), ("C", variant_c)]):
        st, qs = fn(req, doc)
        payload = {"model": MODEL, "state": st, "questions": qs}
        resp = post(payload)
        json.dump({"payload": payload, "response": resp}, open(f"{OUT}/{cid}-{name}.json", "w"), indent=1)
        a = resp["answers"]
        if name == "C":
            probs = {t: a[f"q{i + 1}"]["noul"] for i, t in enumerate(TYPES)}
            got = max(probs, key=probs.get)
            detail = " ".join(f"{t[:4]}={p:.2f}" for t, p in probs.items())
        else:
            got = a["q1"]["choice"]
            detail = " ".join(f"{k[:4]}={v:.2f}" for k, v in a["q1"]["probabilities"].items())
        ok = got == want
        score[name] = score.get(name, 0) + ok
        print(f"{cid:14} {name} want={want:9} got={got:9} {'✓' if ok else '✗'}  {detail}", flush=True)
print("score:", {k: f"{v}/{len(CASES)}" for k, v in score.items()})
