"""Indian-English lexicon: acronyms, casual fillers, protected names, and overrides.

Architecture-agnostic and deterministic. Keeps casual Romanized Indian-English
fillers and local names/places intact while supporting an optional, extensible
pronunciation override dictionary.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# Casual Romanized fillers that must ALWAYS be preserved verbatim.
CASUAL_FILLERS: tuple[str, ...] = (
    "yaar",
    "achha",
    "na",
    "bro",
    "arre",
    "haan",
    "chal",
    "theek hai",
    "abey",
    "bas",
)

# Reference Indian personal & place names guaranteed never to be split/mangled.
INDIAN_NAMES_AND_PLACES: tuple[str, ...] = (
    "Priya",
    "Rohan",
    "Ananya",
    "Vikram",
    "Sharma",
    "Kapoor",
    "Koramangala",
    "Indiranagar",
    "Bandra",
    "Bengaluru",
    "Pune",
    "Jayanagar",
    "Goa",
    "Silk Board",
)

# Curated uppercase initialisms pronounced letter-by-letter in Indian English.
# Strictly matched case-sensitively (never hijacks lowercase English words like
# pan, pin, sim, led, tin, din, tan, pod, cod, raw, air, cat, mat, ram, etc.).
# Excludes ordinary lowercase-colliding short words not in Section B
# (IT, IS, IN, AT, US, OR, AM, NO, SO, DO, GO, ME, MY, WE, BE, AS, BY, ON, OF, UP, AN, TO, HI).
SPOKEN_ACRONYMS: frozenset[str] = frozenset(
    {
        # Existing 85 entries
        "UPI", "OTP", "GST", "ATM", "EMI", "ID", "KYC", "IFSC", "IMPS", "RTGS",
        "QR", "CA", "HDFC", "MG", "NRI", "SBI", "AMC", "OPD", "ECS", "NRE",
        "NRO", "ELSS", "DNC", "DICGC", "HTML", "ATP", "ABC", "UFO", "SMS", "PDF",
        "URL", "CPU", "GPU", "VPN", "BHK", "HSR", "NBFC", "NCR", "DND", "PG",
        "AC", "TV", "HR", "PR", "CEO", "CTO", "CFO", "MBA", "IAS", "IPS",
        "IIT", "IIM", "NIT", "RBI", "SEBI", "IRCTC", "PNR", "ETA", "FYI", "BTW",
        "OMG", "DIY", "FAQ", "WFH", "CTC", "LPA", "TDS", "EPF", "PPF", "NPS",
        "FD", "RD", "COD", "MRP", "EV", "SUV", "CCTV", "USB", "SSD", "OS",
        "API", "AI", "ML", "TTS", "ASR",
        # Payments, Banking & Tax (Section B)
        "GSTIN", "NEFT", "CVV", "CVC", "VPA", "UTR", "RRN", "MMID", "CRN", "IVR",
        "ICICI", "PNB", "BOB", "BOI", "IOB", "IDBI", "IDFC", "RBL", "KVB", "CUB",
        "CSB", "DCB", "UIDAI", "EPFO", "ESIC", "NSDL", "CDSL", "NSE", "BSE", "MCX",
        "IPO", "NFO", "SIP", "SWP", "STP", "NAV", "AUM", "CAGR", "XIRR", "IRR",
        "ROI", "ROE", "PE", "EPS", "VPF", "ULIP", "NSC", "KVP", "SSY", "TCS",
        "ITR", "HRA", "LTA", "PF", "DA", "TA", "CCA", "TAN", "TIN", "CIN",
        "DIN", "LLP", "UAN", "PRAN", "HSN", "SAC", "POD", "AWB", "INR", "FDI",
        "GDP", "CPI", "WPI", "MSME", "SME", "HFC", "MFI", "NPA", "CASA", "CRR",
        "SLR", "MCLR", "EBLR", "FCNR", "OCI", "PIO", "FEMA", "PMLA", "UID", "PMAY",
        "PMJDY",
        # Travel, Govt, Education & Civic (Section B)
        "TAT", "ETD", "RTO", "RC", "DL", "PUC", "FIR", "PIL", "RTI", "IPC",
        "BNS", "CPC", "MLA", "MP", "MLC", "CM", "PM", "HM", "FM", "DM",
        "SDM", "BDO", "SP", "SSP", "DSP", "DCP", "ACP", "SHO", "SI", "ASI",
        "CBI", "ED", "NIA", "RAW", "IB", "BSF", "CRPF", "CISF", "ITBP", "SSB",
        "NSG", "IFS", "IRS", "IES", "UPSC", "SSC", "RRB", "IBPS", "JEE", "CUET",
        "NDA", "CDS", "IIIT", "IISER", "VIT", "SRM", "VTU", "MU", "DU", "JNU",
        "BHU", "AMU", "JU", "PU", "OU", "KU", "CBSE", "ICSE", "ISC", "NCERT",
        "UGC", "AICTE", "MHRD", "DRDO", "HAL", "BEL", "ONGC", "NTPC", "IOCL", "BPCL",
        "HPCL", "CIL", "MTNL", "BSNL", "DGCA", "AAI", "NHAI", "CPWD", "PWD", "MCD",
        "NDMC", "BMC", "BBMP", "GHMC", "GCC", "KMC", "PMC", "PCMC", "SMC", "JMC",
        "KSRTC", "BMTC", "BEST", "DTC", "MTC", "TSRTC", "APSRTC", "MSRTC", "GSRTC",
        "UPSRTC", "RSRTC", "HRTC", "PRTC", "WBTC", "OSRTC", "ASTC", "FSSAI", "BIS",
        "ISI", "DPIIT", "NGO", "CSR", "EVM", "VVPAT", "BPL", "APL", "PDS", "LPG",
        "PNG", "CNG", "DC", "LED", "LCD", "DTH", "OTT", "ISP", "SOS", "ICU",
        "IPD", "ECG", "EKG", "MRI", "CT", "BP", "HB", "WBC", "RBC", "BMI",
        "ORS", "TB", "HIV", "WHO", "BCCI", "IPL", "WPL", "ISL", "PKL", "SAI",
        "IST", "DD", "AIR", "NDTV", "PTI", "ANI", "PVR", "ITC", "DLF", "LTI",
        "HCL", "WNS",
        # Tech & Work (Section B)
        "LLM", "SLM", "VLM", "STT", "NLP", "NLU", "OCR", "RAG", "MCP", "SDK",
        "CLI", "GUI", "UI", "UX", "NPU", "TPU", "HDD", "HDMI", "VGA", "LAN",
        "WAN", "DNS", "DHCP", "TCP", "UDP", "HTTP", "HTTPS", "SSH", "FTP", "SFTP",
        "SSL", "TLS", "JWT", "SQL", "ORM", "CSV", "TSV", "XML", "CSS", "JS",
        "TS", "PHP", "PNG", "JPG", "SVG", "URI", "UUID", "NFC", "GPS", "GSM",
        "LTE", "SLA", "SOP", "KPI", "OKR", "KRA", "PRD", "BRD", "FRD", "RFC",
        "RCA", "UAT", "QA", "QC", "CI", "CD", "SRE", "DBA", "PMO", "IR",
        "BD", "WFO", "PTO", "OOO", "EOD", "COB", "FY", "YTD", "ARR", "MRR",
        "GMV", "GTV", "CAC", "LTV", "ARPU", "DAU", "MAU", "WAU", "CSAT", "MVP",
        "POC", "GTM", "MSA", "SOW", "PO", "GRN", "BOQ", "RFQ", "RFP", "RFI",
    }
)

# Uppercase acronyms read as words (NOT spelled letter-by-letter).
# Left unspelled by normalizer; pronounced strictly case-sensitively via
# CASE_SENSITIVE_OVERRIDES in g2p.py so lowercase English words
# (pan, pin, sim, ram, cat, mat, gate, bits, sail, neat, ...) stay untouched.
WORD_READ_ACRONYMS: frozenset[str] = frozenset(
    {
        "ISRO", "BHIM", "PIN", "PAN", "SIM", "RAM", "ROM", "AIIMS", "BITS",
        "GATE", "NEET", "CAT", "XAT", "MAT", "CLAT", "AFCAT", "NAAC", "NITI",
        "ONDC", "OCEN", "ABHA", "NEAT", "SWAYAM", "DIKSHA", "UMANG", "AGMARK",
        "AYUSH", "MGNREGA", "NOTA", "TRAI", "GAIL", "SAIL", "BHEL", "JSON",
        "YAML", "JPEG", "WAV", "FLAC", "INOX", "SEZ", "NIFTY", "SENSEX",
        "DEMAT", "COVID", "ONNX", "CRED", "OYO", "NASA", "UNESCO",
    }
)

# Case-sensitive mixed-case / alphanumeric / symbol acronym expansions applied
# before number/punctuation normalization so tokens like eKYC, MPIN, C++, B2B,
# Q1, CrPC, IISc, NoSQL, YoY do not get mangled by fallback G2P or number rules.
MIXED_CASE_EXPANSIONS: dict[str, str] = {
    "C++": "C plus plus",
    "e-KYC": "e K Y C",
    "eKYC": "e K Y C",
    "e-SIM": "e SIM",
    "eSIM": "e SIM",
    "CrPC": "C R P C",
    "IISc": "I I S C",
    "NoSQL": "No S Q L",
    "MPIN": "M PIN",
    "TPIN": "T PIN",
    "IPIN": "I PIN",
    "B2B": "B two B",
    "B2C": "B two C",
    "D2C": "D two C",
    "C2C": "C two C",
    "G2C": "G two C",
    "Q1": "Q one",
    "Q2": "Q two",
    "Q3": "Q three",
    "Q4": "Q four",
    "MP3": "M P three",
    "MP4": "M P four",
    "YoY": "Y O Y",
    "MoM": "M O M",
    "QoQ": "Q O Q",
}


class PronunciationLexicon:
    """Extensible local override dictionary for tricky names and acronyms.

    By default, ``overrides`` is empty so Indian names and places remain
    verbatim in normalized text. Users or downstream pipelines may register
    custom spoken overrides or additional letter-by-letter acronyms cleanly.
    """

    def __init__(
        self,
        overrides: dict[str, str] | None = None,
        extra_acronyms: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.overrides: dict[str, str] = dict(overrides or {})
        self.acronyms: frozenset[str] = SPOKEN_ACRONYMS | frozenset(
            a.upper() for a in (extra_acronyms or set())
        )

    @classmethod
    def from_json(cls, path: str | Path) -> PronunciationLexicon:
        """Load overrides (and optional ``_acronyms`` list) from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Lexicon JSON must be an object mapping terms to strings.")
        extra_acronyms: set[str] = set()
        overrides: dict[str, str] = {}
        for key, value in data.items():
            if key == "_acronyms":
                if not isinstance(value, list) or not all(
                    isinstance(v, str) for v in value
                ):
                    raise ValueError("'_acronyms' in lexicon JSON must be a list of strings.")
                extra_acronyms.update(value)
            elif isinstance(value, str):
                overrides[key] = value
            else:
                raise ValueError(
                    f"Lexicon entry for {key!r} must be a string, got {type(value).__name__}."
                )
        return cls(overrides=overrides, extra_acronyms=extra_acronyms)

    def lookup(self, term: str) -> str | None:
        """Look up an explicit pronunciation override (exact or case-insensitive)."""
        if term in self.overrides:
            return self.overrides[term]
        lowered = term.lower()
        for key, val in self.overrides.items():
            if key.lower() == lowered:
                return val
        return None

    def apply_overrides(self, text: str) -> str:
        """Apply any configured custom word-boundary overrides to *text*."""
        if not self.overrides:
            return text
        # Apply longer keys first so multi-word names match before sub-words.
        result = text
        for key in sorted(self.overrides, key=len, reverse=True):
            pattern = re.compile(rf"\b{re.escape(key)}\b")
            result = pattern.sub(self.overrides[key], result)
        return result


DEFAULT_LEXICON = PronunciationLexicon()
