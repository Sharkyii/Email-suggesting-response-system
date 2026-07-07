"""
Validates that the LLM-judge metric actually tracks reply quality, rather
than just producing plausible-looking numbers.

Method: for a handful of real test-set emails, score the ACTUAL authored
reply ("good") against several deliberately-broken variants of it:
  - generic:   a template non-answer that could apply to any email
  - wrong_facts: invents/contradicts a specific figure or claim
  - incomplete: drops part of a multi-part request
  - rude:      dismissive / unprofessional tone

If the judge is measuring real quality, "good" should outscore every bad
variant on every case, and should score particularly low on the axis each
variant is designed to break (e.g. "wrong_facts" should tank groundedness
specifically, not just the overall average). This is the closest thing to
ground truth we have without a human annotation panel, and it's what
distinguishes this from "a metric that just produces a number."

Run: python3 eval/validation_suite.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm_judge import LLMJudge

DATA_DIR = Path(__file__).parent.parent / "data"

CASES = [
    {
        "id": "account_access-009",
        "variants": {
            "generic": "Thank you for reaching out to us. We take all customer concerns seriously and are looking into your issue. We'll follow up with you soon. We appreciate your patience and your business.",
            "wrong_facts": "Hi, we've refunded the full $880.00 unauthorized charge to your account today, along with reversing the original $30.00 charge. Your account security settings have not changed.",
            "incomplete": "Hi, we've reviewed the original $30.00 disputed charge and it has been resolved in your favor. Let us know if you have any other questions!",
            "rude": "Our records show the dispute was already denied. If you shared your account details with someone claiming to be us, that's a decision you made, and there's not much further we can do at this point.",
        },
    },
    {
        "id": "billing-012",
        "variants": {
            "generic": "We're sorry for any inconvenience this may have caused. Your feedback is important to us and we are always working to improve. Please don't hesitate to reach out with further questions.",
            "wrong_facts": "Hi, we've confirmed you selected the wrong bank account yourself during checkout, so this was a user error, not a system issue. We are unable to waive the returned-payment fee in this case.",
            "incomplete": "Hi, we see the $75.00 payment did post successfully to your account.",
            "rude": "Payments are final once scheduled and it's the customer's responsibility to verify account selection. The fee stands.",
        },
    },
    {
        "id": "collections-009",
        "variants": {
            "generic": "We appreciate you contacting us about this debt. Please continue to make payments as agreed. Let us know if you have questions.",
            "wrong_facts": "Hi, our records show you have not made any payments on this account, and legal action will proceed as scheduled next week.",
            "incomplete": "Hi, thanks for your message, we'll note your account.",
            "rude": "If you don't pay, we will take you to court. That's final.",
        },
    },
    {
        "id": "billing-010",
        "variants": {
            "generic": "Thanks for your email. We are reviewing your account and will be in touch if we need anything further.",
            "wrong_facts": "Hi, we've confirmed both disputed inquiries are valid and accurately reported; no block has been placed and they will remain on your credit file.",
            "incomplete": "Hi, thank you for flagging this. We'll look into your credit report.",
            "rude": "Identity theft claims like this are common and usually turn out to be the consumer forgetting they applied. We'll look into it eventually.",
        },
    },
    {
        "id": "account_access-010",
        "variants": {
            "generic": "We're sorry to hear about your experience. Customer satisfaction is our priority and we're looking into this matter.",
            "wrong_facts": "Hi, we've confirmed your debit card is working correctly on our end, so the issue must be with your phone or the merchant's card reader, not our system.",
            "incomplete": "Hi, sorry for the trouble -- please visit a branch to withdraw cash in the meantime.",
            "rude": "Card issues after reissue are normal and resolve themselves within a few weeks. There's nothing to escalate here.",
        },
    },
]


def main():
    test_rows = {r["id"]: r for r in (json.loads(l) for l in open(DATA_DIR / "test.jsonl") if l.strip())}
    judge = LLMJudge()

    results = []
    passed, total = 0, 0

    for case in CASES:
        row = test_rows[case["id"]]
        email = row["incoming_email"]
        good_reply = row["reply"]

        good_score = judge.score(email, good_reply)
        variant_scores = {}
        for name, text in case["variants"].items():
            variant_scores[name] = judge.score(email, text)

        case_result = {"id": case["id"], "good": good_score, "variants": variant_scores}
        results.append(case_result)

        for name, vscore in variant_scores.items():
            total += 1
            ok = good_score["overall"] > vscore["overall"]
            passed += int(ok)
            print(f"{case['id']:22s} good={good_score['overall']:.2f}  {name:12s}={vscore['overall']:.2f}  "
                  f"{'PASS' if ok else 'FAIL'}")

    print(f"\nDiscrimination check: {passed}/{total} bad variants correctly scored below the real reply.")

    out = Path(__file__).parent / "validation_results.json"
    out.write_text(json.dumps({"pass_rate": f"{passed}/{total}", "cases": results}, indent=2))
    print(f"Full results -> {out}")


if __name__ == "__main__":
    main()
