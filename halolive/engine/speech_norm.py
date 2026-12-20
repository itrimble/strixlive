# SPDX-License-Identifier: Apache-2.0
"""Sub-5ms deterministic speech normalizer for clean, accurate TTS pronunciation."""

from __future__ import annotations

import re

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh",
    8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth", 13: "thirteenth",
    14: "fourteenth", 15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
    19: "nineteenth", 20: "twentieth", 21: "twenty-first", 22: "twenty-second", 23: "twenty-third",
    24: "twenty-fourth", 25: "twenty-fifth", 26: "twenty-sixth", 27: "twenty-seventh",
    28: "twenty-eighth", 29: "twenty-ninth", 30: "thirtieth", 31: "thirty-first",
}
_MONTHS = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] + (f" {_ONES[r]}" if r else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" + (f" {int_to_words(r)}" if r else "")
    for unit_val, unit_name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")):
        if n >= unit_val:
            lead, rem = divmod(n, unit_val)
            return f"{int_to_words(lead)} {unit_name}" + (f" {int_to_words(rem)}" if rem else "")
    return str(n)


def decimal_to_words(raw: str) -> str:
    s = raw.replace(",", "").strip()
    if "." not in s:
        return int_to_words(int(s))
    whole_s, frac_s = s.split(".", 1)
    whole_w = int_to_words(int(whole_s or "0"))
    if not frac_s:
        return whole_w
    if len(frac_s) == 2 and frac_s.isdigit():
        return f"{whole_w} point " + " ".join(_ONES[int(ch)] for ch in frac_s)
    return f"{whole_w} point " + " ".join(_ONES[int(ch)] for ch in frac_s if ch.isdigit())


def _year_to_words(y: int) -> str:
    if 2000 <= y <= 2009:
        return f"two thousand {int_to_words(y - 2000)}" if y > 2000 else "two thousand"
    if 1900 <= y <= 2099:
        hi, lo = divmod(y, 100)
        lo_w = f"oh {int_to_words(lo)}" if 0 < lo < 10 else ("hundred" if lo == 0 else int_to_words(lo))
        return f"{int_to_words(hi)} {lo_w}"
    return int_to_words(y)


def _ip_octet_words(octet: str) -> str:
    n = int(octet)
    if n < 100:
        return int_to_words(n)
    return f"{_ONES[n // 100]} {int_to_words(n % 100)}" if n % 100 else f"{_ONES[n // 100]} zero zero"


_BACKTICK_CMD_RE = re.compile(r"`([^`\n]+)`")
_URL_RE = re.compile(r"\b(https?://[^\s<>()]+)", re.IGNORECASE)
_CURRENCY_RE = re.compile(r"\$(\d[\d,]*(?:\.\d{1,2})?)")
_DATE_US_RE = re.compile(r"\b(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])/((?:19|20)\d{2})\b")
_CIDR_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})/(\d{1,2})\b")
_IPV4_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")
_IPV6_LOOPBACK_RE = re.compile(r"(?<!\w)::1\b")
_SEMVER_RE = re.compile(r"\bv(\d+(?:\.\d+)+)(?:-(alpha|beta|rc)\.?(\d+))?\b", re.IGNORECASE)
_SCI_RE = re.compile(r"\b(\d+(?:\.\d+)?)[eE]([+-]?\d+)\b")
_TEMP_C_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*°\s*C\b")
_TEMP_F_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*°\s*F\b")
_UNIT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(GHz|MHz|Gbps|Mbps|TB|GB|MB|KB|mm|ms)\b")
_SQRT_RE = re.compile(r"√\s*(\d+(?:\.\d+)?|\([^)]+\))")
_VAR_POW_RE = re.compile(r"([a-zA-Z])\s*(?:²|\^\s*2)\b|([a-zA-Z])\s*(?:³|\^\s*3)\b|(\d+)\s*\^\s*(\d+)")
_TILDE_PATH_RE = re.compile(r"~/([A-Za-z0-9_.\-/]+)")
_ALL_OVER_RE = re.compile(r"\(([^()\n]{2,64})\)\s*/\s*(\d+)")
_FRAC_NUM_RE = re.compile(r"\b(\d+)\s*/\s*(\d+)\b")
_CLI_FLAG_RE = re.compile(r"(?<![A-Za-z0-9])-([a-zA-Z]{1,4})\b")

_UNIT_NAMES = {
    "GHz": "gigahertz",
    "MHz": "megahertz",
    "Gbps": "gigabits per second",
    "Mbps": "megabits per second",
    "TB": "terabytes",
    "GB": "gigabytes",
    "MB": "megabytes",
    "KB": "kilobytes",
    "mm": "millimeters",
    "ms": "milliseconds",
}

_TECH_DICT: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bNginx\b", re.IGNORECASE), "engine X"),
    (re.compile(r"\bKubernetes\b", re.IGNORECASE), "Kubernetes"),
    (re.compile(r"\bPostgreSQL\b", re.IGNORECASE), "post gres Q L"),
    (re.compile(r"\bSQLite\b", re.IGNORECASE), "sequel lite"),
    (re.compile(r"\bXcode\b", re.IGNORECASE), "Xcode"),
    (re.compile(r"\bmacOS\b"), "mac O S"),
    (re.compile(r"\biOS\b"), "i O S"),
    (re.compile(r"\bQwen3\b", re.IGNORECASE), "Chwen three"),
    (re.compile(r"\bKokoro\b", re.IGNORECASE), "ko kor oh"),
    (re.compile(r"\bgfx1151\b", re.IGNORECASE), "G F X eleven fifty-one"),
    (re.compile(r"\bROCm\b", re.IGNORECASE), "R O C m"),
    (re.compile(r"\bGGUF\b"), "G G U F"),
    (re.compile(r"\bSwiftUI\b", re.IGNORECASE), "Swift U I"),
    (re.compile(r"\bH2O\b"), "H two O"),
    (re.compile(r"\bCO2\b"), "C O two"),
    (re.compile(r"\bMobile,\s*AL\b"), "Mo beel, Alabama"),
    (re.compile(r"\bDauphin\b", re.IGNORECASE), "Daw fin"),
)


def _expand_cli_command(cmd: str) -> str:
    s = cmd.strip()
    s = re.sub(r"\bls\b", "L S", s)
    s = _TILDE_PATH_RE.sub(lambda m: "tilde slash " + m.group(1).replace(".", "dot ").replace("/", " slash "), s)
    s = _CLI_FLAG_RE.sub(lambda m: "dash " + (" ".join(m.group(1).upper()) if len(m.group(1)) > 1 else m.group(1)), s)
    s = s.replace('"', "").replace("'", "")
    s = re.sub(r"\s*/\s*", " slash ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_for_speech(text: str) -> str:
    """Normalize currencies, dates, IPs, URLs, math, units, heteronyms, and tech terms cleanly."""
    s = text or ""
    if not s:
        return ""

    # 1. URLs
    def _url_sub(m: re.Match[str]) -> str:
        u = re.sub(r"^https?://", "", m.group(1), flags=re.IGNORECASE).rstrip(".,);")
        u = u.replace(".", " dot ").replace("/", " slash ").replace("-", " dash ").replace("_", " underscore ")
        return re.sub(r"\s+", " ", u).strip()

    s = _URL_RE.sub(_url_sub, s)

    # 2. Inline code spans (e.g. `git commit -m "fix"` and `ls -la ~/.config`)
    s = _BACKTICK_CMD_RE.sub(lambda m: _expand_cli_command(m.group(1)), s)

    # 3. Currency ($1,204.50 -> one thousand two hundred four dollars and fifty cents)
    def _cur_sub(m: re.Match[str]) -> str:
        raw = m.group(1).replace(",", "")
        if "." in raw:
            d_s, c_s = raw.split(".", 1)
            dollars = int(d_s or "0")
            cents = int((c_s + "00")[:2])
            d_unit = "dollar" if dollars == 1 else "dollars"
            if cents == 0:
                return f"{int_to_words(dollars)} {d_unit}"
            c_unit = "cent" if cents == 1 else "cents"
            return f"{int_to_words(dollars)} {d_unit} and {int_to_words(cents)} {c_unit}"
        dollars = int(raw)
        return f"{int_to_words(dollars)} {'dollar' if dollars == 1 else 'dollars'}"

    s = _CURRENCY_RE.sub(_cur_sub, s)

    # 4. US dates (MM/DD/YYYY)
    def _date_sub(m: re.Match[str]) -> str:
        mo, dy, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        m_name = _MONTHS[mo] if 1 <= mo <= 12 else str(mo)
        d_word = _ORDINALS.get(dy, int_to_words(dy))
        return f"{m_name} {d_word}, {_year_to_words(yr)}"

    s = _DATE_US_RE.sub(_date_sub, s)

    # 5. CIDR, IPv4, IPv6 ::1
    s = _CIDR_RE.sub(
        lambda m: f"{' dot '.join(_ip_octet_words(m.group(i)) for i in range(1, 5))}, slash {int_to_words(int(m.group(5)))}",
        s,
    )
    s = _IPV4_RE.sub(lambda m: " dot ".join(_ip_octet_words(m.group(i)) for i in range(1, 5)), s)
    s = _IPV6_LOOPBACK_RE.sub("colon colon one", s)

    # 6. Semver (v2.4.1-beta.3)
    def _semver_sub(m: re.Match[str]) -> str:
        parts = [int_to_words(int(p)) for p in m.group(1).split(".") if p.isdigit()]
        out = "version " + " point ".join(parts)
        if m.group(2):
            pre = m.group(2).lower()
            pre_word = "R C" if pre == "rc" else pre
            out += f", {pre_word} {int_to_words(int(m.group(3)))}" if m.group(3) else f", {pre_word}"
        return out

    s = _SEMVER_RE.sub(_semver_sub, s)

    # 7. Scientific notation, temperatures, units
    def _sci_sub(m: re.Match[str]) -> str:
        mant = decimal_to_words(m.group(1))
        exp = int(m.group(2))
        exp_w = f"minus {int_to_words(-exp)}" if exp < 0 else int_to_words(exp)
        return f"{mant} times 10 to the {exp_w}"

    s = _SCI_RE.sub(_sci_sub, s)
    s = _TEMP_C_RE.sub(lambda m: f"{decimal_to_words(m.group(1))} degrees Celsius", s)
    s = _TEMP_F_RE.sub(lambda m: f"{decimal_to_words(m.group(1))} degrees Fahrenheit", s)
    s = _UNIT_RE.sub(lambda m: f"{decimal_to_words(m.group(1))} {_UNIT_NAMES.get(m.group(2), m.group(2))}", s)
    s = re.sub(r"\b(\d+\.\d+)\b", lambda m: decimal_to_words(m.group(1)), s)

    # 8. Math & paths
    s = _ALL_OVER_RE.sub(lambda m: f"{m.group(1).strip()}, all over {int_to_words(int(m.group(2)))}", s)
    s = _SQRT_RE.sub(
        lambda m: "the square root of " + (int_to_words(int(m.group(1))) if m.group(1).isdigit() else m.group(1)),
        s,
    )
    def _pow_sub(m: re.Match[str]) -> str:
        if m.group(1):
            return f"{m.group(1)} squared"
        if m.group(2):
            return f"{m.group(2)} cubed"
        return f"{int_to_words(int(m.group(3)))} to the power of {int_to_words(int(m.group(4)))}"

    s = _VAR_POW_RE.sub(_pow_sub, s)
    s = _TILDE_PATH_RE.sub(lambda m: "tilde slash " + m.group(1).replace(".", "dot ").replace("/", " slash "), s)
    s = _FRAC_NUM_RE.sub(lambda m: f"{int_to_words(int(m.group(1)))} over {int_to_words(int(m.group(2)))}", s)
    s = s.replace("±", " plus or minus ").replace("−", " minus ")
    s = re.sub(r"(?<=[\w\s])\+(?=[\w\s])", " plus ", s)
    s = re.sub(r"(?<=[\w\s])=(?=[\w\s])", " equals ", s)
    if "equals" in s or "squared" in s or "plus or minus" in s:
        s = re.sub(r"(?<=[0-9A-Za-z])\s*-\s*(?=[A-Za-z0-9])", " minus ", s)
        s = re.sub(r"\b(\d+)([A-Za-z])\b", lambda m: f"{int_to_words(int(m.group(1)))} {m.group(2)}", s)
        s = re.sub(r"\b(\d+)\b", lambda m: int_to_words(int(m.group(1))) if int(m.group(1)) <= 999 else m.group(1), s)

    # 9. Titles, Saint vs Street, Ave, p.m./a.m.
    s = re.sub(r"\bDr\.", "Doctor", s)
    s = re.sub(r"\bMr\.", "Mister", s)
    s = re.sub(r"\bMrs\.", "Missus", s)
    s = re.sub(r"\bMs\.", "Miz", s)
    s = re.sub(r"\bp\.m\.", "P M", s, flags=re.IGNORECASE)
    s = re.sub(r"\ba\.m\.", "A M", s, flags=re.IGNORECASE)
    # "on St. John St." -> Saint John Street; bare "St" after name -> Street
    s = re.sub(r"\bSt\.\s+([A-Z][a-z]+)\s+St\.?\b", r"Saint \1 Street", s)
    s = re.sub(r"\b([A-Z][a-z]+)\s+St\b\.?", r"\1 Street", s)
    s = re.sub(r"\bSt\.\s+([A-Z][a-z]+)", r"Saint \1", s)
    s = re.sub(r"\bAve\.?\b", "Avenue", s)

    # 10. Heteronyms (context clues)
    s = re.sub(r"\b(I|we|they|you|he|she)\s+read\s+(the\s+\w+\s+yesterday)\b", r"\1 red \2", s, flags=re.IGNORECASE)
    s = re.sub(r"\bwill\s+wind\s+down\b", "will wynd down", s, flags=re.IGNORECASE)

    # 11. Tech pronunciation dictionary & chemistry
    for pat, repl in _TECH_DICT:
        s = pat.sub(repl, s)

    # 12. Guarantee zero raw $, /, ^, ~, °, √ characters remain
    s = (
        s.replace("$", " dollars ")
        .replace("/", " slash ")
        .replace("^", " to the power of ")
        .replace("~", " tilde ")
        .replace("°", " degrees ")
        .replace("√", " square root of ")
    )
    return re.sub(r"\s+", " ", s).strip()
