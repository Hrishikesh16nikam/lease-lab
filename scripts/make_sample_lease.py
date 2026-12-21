"""Builds data/public/sample-lease.pdf: a synthetic lease with fictional parties.

Written for this project so the test set is public and reproducible. Not legal
advice, and not based on any real person's lease. Needs reportlab (dev only):
    pip install reportlab && python scripts/make_sample_lease.py
"""
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

SECTIONS = [
    ("RESIDENTIAL LEASE AGREEMENT", None),
    ("1. Parties", "This Lease is made between Northgate Property Group LLC (\"Landlord\") and Jordan Avery (\"Tenant\"). Landlord may be reached at leasing@northgate-example.com or (617) 555-0142."),
    ("2. Premises", "Landlord leases to Tenant the apartment known as Unit 4B, 128 Linden Street, Boston, Massachusetts 02115, together with one assigned storage locker in the basement. No parking space is included."),
    ("3. Term", "The term of this Lease begins on September 1, 2026 and ends on August 31, 2027."),
    ("4. Rent", "Tenant shall pay monthly rent of $2,450.00, due on the first day of each month. Rent shall be paid through the Landlord's online portal or by check payable to Northgate Property Group LLC."),
    ("5. Late Payment", "If rent remains unpaid thirty (30) days after it is due, Tenant shall pay a late fee of $50.00. No late fee shall be charged before rent is thirty days late."),
    ("6. Security Deposit and Last Month's Rent", "Before occupancy, Tenant shall pay a security deposit of $2,450.00 and last month's rent of $2,450.00. The security deposit will be held in a separate interest-bearing account, and Landlord shall return the deposit, with interest, within thirty (30) days after the Lease ends, less any lawful deductions itemized in writing."),
    ("7. Utilities", "Landlord shall pay for water, sewer and heat. Tenant shall pay for electricity, internet and cooking gas, and shall place those accounts in Tenant's name before the term begins."),
    ("8. Maintenance and Repairs", "Tenant shall keep the Premises clean and shall promptly report any needed repairs through the online portal. Landlord shall make necessary repairs within a reasonable time. Tenant is responsible for replacing light bulbs and smoke detector batteries."),
    ("9. Entry by Landlord", "Landlord may enter the Premises to inspect, make repairs or show the Premises to prospective tenants or buyers, after giving Tenant at least twenty-four (24) hours' notice, except in an emergency."),
    ("10. Pets", "No dogs or cats are permitted without Landlord's prior written consent. Fish in an aquarium of ten gallons or less are permitted."),
    ("11. Subletting and Assignment", "Tenant shall not sublet the Premises or assign this Lease without Landlord's prior written consent, which shall not be unreasonably withheld. Any approved subtenant must complete Landlord's standard application."),
    ("12. Renewal", "This Lease shall automatically renew for successive one-year terms unless either party gives written notice of non-renewal at least sixty (60) days before the end of the current term. Rent for any renewal term may increase by no more than five percent."),
    ("13. Early Termination", "Tenant may end this Lease early by giving sixty (60) days' written notice and paying an early termination fee equal to one month's rent. Upon payment, Tenant is released from rent owed after the termination date."),
    ("14. Smoking", "Smoking of any substance is prohibited inside the Premises, in common areas and on balconies."),
    ("15. Lead Paint Disclosure", "The building was constructed before 1978. Tenant acknowledges receipt of the Tenant Lead Law Notification and the Tenant Certification Form."),
    ("16. Notices", "All notices under this Lease must be in writing and delivered by hand, by mail, or by email to the addresses in Section 1."),
    ("17. Entire Agreement", "This Lease is the entire agreement between the parties and may be changed only in a writing signed by both parties."),
    ("Signatures", "Landlord: Northgate Property Group LLC, by Morgan Ellis, Property Manager. Tenant: Jordan Avery. Date: July 15, 2026."),
]

def main() -> None:
    out = Path(__file__).resolve().parents[1] / "data" / "public" / "sample-lease.pdf"
    styles = getSampleStyleSheet()
    story = []
    for heading, body in SECTIONS:
        story.append(Paragraph(heading, styles["Title" if body is None else "Heading3"]))
        if body:
            story.append(Paragraph(body, styles["BodyText"]))
            story.append(Spacer(1, 10))
    SimpleDocTemplate(str(out), pagesize=letter, title="Sample residential lease (synthetic)").build(story)
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
