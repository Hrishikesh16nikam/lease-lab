import json
import unittest
from pathlib import Path

from leaselab.answer import ask, check, parse
from leaselab.extract import read_pdf
from leaselab.llm import ScriptedModel
from leaselab.redact import redact
from leaselab.retrieve import BM25
from leaselab.segment import segment

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "public" / "sample-lease.pdf"
CLAUSES = segment(read_pdf(SAMPLE))
BY_HEADING = {c.heading: c for c in CLAUSES}


def reply(status, answer, citations):
    return json.dumps({"status": status, "answer": answer, "citations": [{"clause": c, "quote": q} for c, q in citations]})


class Segmentation(unittest.TestCase):
    def test_finds_every_numbered_section_and_the_signature_block(self):
        headings = [c.heading for c in CLAUSES]
        for n, name in [(1, "Parties"), (6, "Security Deposit and Last Month's Rent"), (12, "Renewal"), (17, "Entire Agreement")]:
            self.assertIn(f"{n}. {name}", headings)
        self.assertIn("Signatures", headings)

    def test_clauses_keep_their_page(self):
        self.assertEqual(BY_HEADING["4. Rent"].page_start, 1)
        self.assertEqual(BY_HEADING["12. Renewal"].page_start, 2)

    def test_falls_back_to_paragraphs_without_structure(self):
        from leaselab.extract import Page
        cl = segment([Page(1, "the rent is due monthly.\n\npets are not allowed here.")])
        self.assertEqual(len(cl), 2)


class Redaction(unittest.TestCase):
    def test_removes_contacts_and_listed_names_but_keeps_money_and_dates(self):
        text = BY_HEADING["1. Parties"].text + " Rent is $2,450.00 from September 1, 2026."
        out = redact(text, ["Jordan Avery"])
        self.assertNotIn("leasing@northgate-example.com", out)
        self.assertNotIn("555-0142", out)
        self.assertNotIn("Jordan Avery", out)
        self.assertIn("[EMAIL]", out)
        self.assertIn("$2,450.00", out)
        self.assertIn("September 1, 2026", out)

    def test_account_numbers_are_removed(self):
        self.assertIn("[ACCOUNT]", redact("Pay to account 004512378901 by ACH."))


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.index = BM25(CLAUSES)

    def top(self, q):
        return self.index.search(q, k=3)[0][0].heading

    def test_common_questions_find_the_right_section(self):
        self.assertEqual(self.top("When is rent due?"), "4. Rent")
        self.assertEqual(self.top("Can I have a dog?"), "10. Pets")
        self.assertEqual(self.top("Can I sublet my apartment?"), "11. Subletting and Assignment")
        self.assertEqual(self.top("Does the lease renew automatically?"), "12. Renewal")
        self.assertEqual(self.top("How do I break the lease early?"), "13. Early Termination")
        self.assertEqual(self.top("How much notice before the landlord can enter?"), "9. Entry by Landlord")


class Verification(unittest.TestCase):
    """The model is scripted here: these tests check that code catches bad answers."""

    def test_accepts_an_exact_quote(self):
        rent = BY_HEADING["4. Rent"]
        m = ScriptedModel([reply("answered", "Rent is $2,450 a month, due on the 1st.", [(rent.id, "monthly rent of $2,450.00, due on the first day of each month")])])
        r = ask("When is rent due?", CLAUSES, m)
        self.assertEqual(r.status, "answered")
        self.assertEqual(r.citations[0].page, 1)
        self.assertEqual(r.attempts, 1)

    def test_a_made_up_quote_is_retried_then_refused(self):
        rent = BY_HEADING["4. Rent"]
        fake = reply("answered", "Rent is due on the 5th.", [(rent.id, "rent is due on the fifth day of each month")])
        m = ScriptedModel([fake, fake])
        r = ask("When is rent due?", CLAUSES, m)
        self.assertEqual(r.status, "unverified")
        self.assertEqual(r.attempts, 2)
        self.assertIn("rejected", m.calls[1])

    def test_a_retry_can_recover(self):
        rent = BY_HEADING["4. Rent"]
        bad = reply("answered", "x", [(rent.id, "payable on the fifth of the month always")])
        good = reply("answered", "Due on the 1st.", [(rent.id, "due on the first day of each month")])
        r = ask("When is rent due?", CLAUSES, ScriptedModel([bad, good]))
        self.assertEqual((r.status, r.attempts), ("answered", 2))

    def test_citing_a_clause_that_was_not_provided_is_rejected(self):
        shown = {CLAUSES[3].id: CLAUSES[3]}
        problems = check(parse(reply("answered", "x", [("C99", "some words here to quote")])), shown, {k: v.text for k, v in shown.items()})
        self.assertTrue(any("not provided" in p for p in problems))

    def test_not_stated_is_a_valid_answer(self):
        r = ask("Is there a gym in the building?", CLAUSES, ScriptedModel([reply("not_stated", "The lease doesn't say.", [])]))
        self.assertEqual(r.status, "not_stated")

    def test_an_answer_without_citations_is_rejected(self):
        bad = reply("answered", "Pets are fine.", [])
        r = ask("Can I have a dog?", CLAUSES, ScriptedModel([bad, bad]))
        self.assertEqual(r.status, "unverified")

    def test_quotes_are_checked_against_redacted_text_the_model_saw(self):
        parties = BY_HEADING["1. Parties"]
        m = ScriptedModel([reply("answered", "Email [EMAIL].", [(parties.id, "Landlord may be reached at [EMAIL] or [PHONE]")])])
        r = ask("How do I contact the landlord?", CLAUSES, m, names=["Jordan Avery"])
        self.assertEqual(r.status, "answered")
        self.assertNotIn("leasing@northgate-example.com", m.calls[0])
        self.assertNotIn("Jordan Avery", m.calls[0])

    def test_malformed_json_is_handled(self):
        r = ask("When is rent due?", CLAUSES, ScriptedModel(["sorry, I can't", "still not json"]))
        self.assertEqual(r.status, "unverified")


if __name__ == "__main__":
    unittest.main()
