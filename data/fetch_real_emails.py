"""
Fetches real consumer complaint narratives from the CFPB Consumer Complaint
Database public API (no auth key required):
  https://www.consumerfinance.gov/data-research/consumer-complaints/

These are real, first-person, unedited text written by real consumers about
real billing/account/credit/loan problems -- functionally the same kind of
message that lands in a company's support/billing@ shared inbox, just routed
through a financial regulator instead of straight to the company. CFPB
already redacts PII in the narrative (replaced with "XXXX"), so no further
scrubbing is required.

We map 6 CFPB "product" categories onto shared-inbox-style categories that
mirror what Hiver customers actually handle (billing@, ap@, support@):

  Credit card                                  -> billing
  Debt collection                              -> collections
  Checking or savings account                  -> account_access
  Credit reporting or other personal consumer
    reports                                     -> credit_reporting
  Mortgage / Student loan / Vehicle loan/lease  -> loan_servicing
  Money transfer, virtual currency, or money
    service                                     -> money_transfer

Run: python3 data/fetch_real_emails.py
Writes: data/real_complaints_raw.jsonl (~1200 real narratives)
"""
import json
import time
import urllib.request
import urllib.parse
from pathlib import Path

API = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
OUT = Path(__file__).parent / "real_complaints_raw.jsonl"

PRODUCT_TO_CATEGORY = {
    "Credit card": "billing",
    "Debt collection": "collections",
    "Checking or savings account": "account_access",
    "Credit reporting or other personal consumer reports": "credit_reporting",
    "Mortgage": "loan_servicing",
    "Student loan": "loan_servicing",
    "Vehicle loan or lease": "loan_servicing",
    "Money transfer, virtual currency, or money service": "money_transfer",
}

PER_PRODUCT_TARGET = 220  # ~1200-1300 total across 6 categories (loan_servicing gets 3x)


def fetch_product(product, size=220):
    params = {
        "size": size,
        "has_narrative": "true",
        "field": "complaint_what_happened",
        "product": product,
        "sort": "relevance_desc",
    }
    url = API + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = json.loads(resp.read())
    return data["hits"]["hits"]


def clean(text):
    return " ".join(text.split())


def main():
    seen_ids = set()
    rows = []
    for product, category in PRODUCT_TO_CATEGORY.items():
        try:
            hits = fetch_product(product, size=PER_PRODUCT_TARGET)
        except Exception as e:
            print(f"  ! failed for {product}: {e}")
            continue
        kept = 0
        for h in hits:
            src = h["_source"]
            cid = src.get("complaint_id")
            narrative = src.get("complaint_what_happened") or ""
            narrative = clean(narrative)
            wc = len(narrative.split())
            if cid in seen_ids or not (40 <= wc <= 350):
                continue
            seen_ids.add(cid)
            rows.append({
                "source_id": cid,
                "category": category,
                "cfpb_product": src.get("product"),
                "issue": src.get("issue"),
                "sub_issue": src.get("sub_issue"),
                "company": src.get("company"),
                "word_count": wc,
                "incoming_email": narrative,
            })
            kept += 1
        print(f"{product} -> {category}: kept {kept} / {len(hits)} fetched")
        time.sleep(0.3)

    OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"\nTotal real complaints saved: {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
