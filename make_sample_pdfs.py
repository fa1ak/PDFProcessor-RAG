from fpdf import FPDF
from pathlib import Path

# Replace common Unicode punctuation with ASCII so FPDF (latin-1) won't choke
def sanitize(s: str) -> str:
    replacements = {
        "\u2013": "-",   # en dash –
        "\u2014": "-",   # em dash —
        "\u2018": "'",   # ‘
        "\u2019": "'",   # ’
        "\u201c": '"',   # “
        "\u201d": '"',   # ”
        "\u2022": "-",   # •
        "\u00a0": " ",   # non-breaking space
        "\u2026": "...", # …
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    # Final defensive pass: drop any other non-latin1 chars
    return s.encode("latin-1", "ignore").decode("latin-1")

def make_pdf(path: str, title: str, paragraphs: list[str]):
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=18)
    pdf.cell(0, 10, sanitize(title), ln=1)
    pdf.set_font("Helvetica", size=12)

    for p in paragraphs:
        p = sanitize(p)
        for line in p.split("\n"):
            pdf.multi_cell(0, 7, line)
        pdf.ln(2)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pdf.output(path)

# PDF 1: Safety Manual
safety_paras = [
    "Emergency Response - General Steps:\n1) Assess the situation and ensure personal safety.\n2) Alert the command center and nearby personnel.\n3) Isolate the area and shut down relevant equipment if safe to do so.\n4) Follow site-specific ER Plans for incident type.\n5) Document actions and hand over to ER team.",
    "Fire Response - Quick Guide:\n- Raise alarm immediately.\n- Use appropriate extinguisher class (A/B/C) only if trained.\n- Evacuate along marked routes; do not use elevators.\n- Account for all personnel at assembly point.",
    "PPE Basics:\n- Always wear hard hats, safety glasses, high-visibility vests, and steel-toe boots in designated areas.\n- For chemical handling, use gloves compatible with the substance and ensure eyewash/shower stations are accessible.",
    "Incident Reporting:\n- Log incidents in SmartTrack within 10 minutes.\n- Include time, location, equipment involved, witness statements, and initial corrective actions."
] * 2

make_pdf("data/Safety_Manual.pdf", "Site Safety & ER Manual", safety_paras)

# PDF 2: Hazmat SOP
hazmat_paras = [
    "Chemical Spill - Immediate Actions:\n1) Do not touch the substance.\n2) Isolate the area; restrict access.\n3) If vapors are present, ventilate if trained and safe.\n4) Use absorbents compatible with the chemical.\n5) Dispose per hazardous waste guidelines.",
    "Classification & Labels:\n- Review SDS before handling.\n- Ensure containers are labeled with GHS pictograms and hazard statements.",
    "Decontamination:\n- Remove contaminated PPE carefully.\n- Dispose of absorbents and PPE in designated hazmat bins.\n- Wash exposed skin thoroughly and seek medical attention if needed.",
    "Post-Incident Review:\n- Record root cause, corrective actions, and improvement opportunities.\n- Update ER Plans and retrain teams if gaps are identified."
] * 2

make_pdf("data/Hazmat_SOP.pdf", "Hazardous Materials SOP", hazmat_paras)
print("Created: data/Safety_Manual.pdf, data/Hazmat_SOP.pdf")
