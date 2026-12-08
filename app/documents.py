"""Document intake: read salary slip, bank statement and KYC (PDF or image) into fields."""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader

IMAGE_TYPES = {".png", ".jpg", ".jpeg"}


class DocumentError(ValueError):
    pass


def _ocr(path: Path) -> str:
    import pytesseract
    from PIL import Image
    with Image.open(path) as img:
        return pytesseract.image_to_string(img, config="--psm 6", timeout=60)


def read_text(path) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    try:
        if ext in IMAGE_TYPES:
            return _ocr(path)
        if ext == ".txt":
            return path.read_text(encoding="utf-8")
        if ext != ".pdf":
            raise DocumentError(f"Unsupported file type: {ext}")
        reader = PdfReader(path)
        if len(reader.pages) > 20:
            raise DocumentError("PDF has more than 20 pages")
        text = "\n".join(p.extract_text() or "" for p in reader.pages)
        if text.strip():
            return text
        if not shutil.which("pdftoppm"):
            raise DocumentError("Scanned PDF needs poppler-utils (pdftoppm) installed")
        with tempfile.TemporaryDirectory() as tmp:  # scanned PDF: rasterise, then OCR
            subprocess.run(["pdftoppm", "-r", "200", "-png", str(path), f"{tmp}/p"],
                           check=True, timeout=60)
            return "\n".join(_ocr(p) for p in sorted(Path(tmp).glob("*.png")))
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"Could not read document ({type(exc).__name__})") from exc


def _money(s: str) -> float:
    return float(s.replace(",", ""))


def _find(pattern: str, text: str, label: str) -> str:
    m = re.search(pattern, text, re.I | re.M)
    if not m:
        raise DocumentError(f"Could not find '{label}' in document")
    return m.group(1).strip()


NUM = r"([\d,]+(?:\.\d+)?)"


def parse_salary_slip(text: str) -> dict:
    return {
        "name": _find(r"Employee Name\s*:\s*(.+)$", text, "Employee Name"),
        "monthly_income": _money(_find(r"Net Pay\s*:\s*(?:INR|Rs\.?)?\s*" + NUM, text, "Net Pay")),
        "employment_years": float(_find(r"Years of Service\s*:\s*([\d.]+)", text, "Years of Service")),
    }


def parse_kyc(text: str) -> dict:
    return {
        "name": _find(r"Full Name\s*:\s*(.+)$", text, "Full Name"),
        "age": int(_find(r"Age\s*:\s*(\d+)", text, "Age")),
    }


TXN = re.compile(r"^(\d{4}-\d{2})-\d{2}\s+(.+?)\s+(CR|DR)\s+" + NUM + r"\s+" + NUM + r"\s*$", re.M)


def parse_bank_statement(text: str) -> dict:
    txns = TXN.findall(text)
    if not txns:
        raise DocumentError("No transactions found in bank statement")
    months = sorted({t[0] for t in txns})
    n = len(months)
    pick = lambda word, side: [_money(t[3]) for t in txns if word in t[1].upper() and t[2] == side]
    salary = pick("SALARY", "CR")
    month_end = {t[0]: _money(t[4]) for t in txns}  # last balance seen in each month
    return {
        "name": _find(r"Account Holder\s*:\s*(.+)$", text, "Account Holder"),
        "months": n,
        "salary_credit": round(sum(salary) / n),
        "existing_emi": round(sum(pick("EMI", "DR")) / n),
        "bounced_payments": sum(1 for t in txns if "BOUNCE" in t[1].upper()),
        "avg_bank_balance": round(sum(month_end.values()) / n),
    }


def intake(salary_path, bank_path, kyc_path) -> dict:
    slip = parse_salary_slip(read_text(salary_path))
    bank = parse_bank_statement(read_text(bank_path))
    kyc = parse_kyc(read_text(kyc_path))
    norm = lambda s: " ".join(s.lower().split())
    gap = abs(slip["monthly_income"] - bank["salary_credit"]) / max(slip["monthly_income"], 1)
    return {
        "applicant_name": kyc["name"],
        "fields": {
            "age": kyc["age"],
            "monthly_income": slip["monthly_income"],
            "employment_years": slip["employment_years"],
            "existing_emi": bank["existing_emi"],
            "bounced_payments": bank["bounced_payments"],
            "avg_bank_balance": bank["avg_bank_balance"],
        },
        "checks": {
            "name_match": len({norm(slip["name"]), norm(bank["name"]), norm(kyc["name"])}) == 1,
            "salary_gap": round(gap, 3),
            "statement_months": bank["months"],
        },
    }
