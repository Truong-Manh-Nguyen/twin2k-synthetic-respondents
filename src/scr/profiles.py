"""Allowlisted respondent profiles and leakage checks.

Only wave 1-3 *non-target* variables enter profiles. Target = W4 QID9_1..40. Because wave 3 repeats
the same 40 purchase items, every QID9_* field from W1-3, every price string and every raw
purchase/choice field is denied regardless of wave. ``full_persona`` / persona summaries are never
used (they are unfiltered and contain the repeated purchase answers).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import pandas as pd

# Demographics block, wave 1 (instrument docs: docs/intro/blocks/wave_1/Demographics_wave_1.md).
DEFAULT_ALLOWLIST: dict[str, str] = {
    "QID11": "region", "QID12": "sex", "QID13": "age_group", "QID14": "education",
    "QID15": "race_origin", "QID16": "us_citizen", "QID17": "marital_status", "QID18": "religion",
    "QID19": "religious_attendance", "QID20": "party", "QID21": "family_income",
    "QID22": "political_views", "QID23": "household_size", "QID24": "employment",
}
# Patterns are applied to a NORMALISED name (lower-case, whitespace collapsed, stripped) so that
# variants such as "1_choice questions", " QID9_3 ", "Q295 (copy)" are all caught.
DENY_PATTERNS = [
    re.compile(r"qid9_\d+"),            # the 40 purchase items (W3 repeat and W4 target), any suffix
    re.compile(r"q295"),                 # raw W4 purchase columns
    re.compile(r"choice"),               # raw W3 purchase columns e.g. "1_choice questions"
    re.compile(r"rand ?dollars?"),       # price strings (both waves)
    re.compile(r"price"),
    re.compile(r"persona|summary"),
    re.compile(r"purchas|buy"),
]


def norm_col(c: str) -> str:
    return re.sub(r"\s+", " ", str(c)).strip().lower()


FORBIDDEN_PROFILE_TEXT = re.compile(r"priced at|purchase the product|would you or would you not", re.I)


class LeakageError(RuntimeError):
    pass


def check_allowlist(allow: dict[str, str], w4_columns: list[str] | None = None) -> list[str]:
    """Raise on any deny-pattern hit. Return allowlisted columns that also occur in the W4 file.

    Values are always read from the W1-3 file. A W4 overlap is reported (repeated non-target
    question) rather than fatal; the target items themselves are already denied by pattern.
    """
    for col in allow:
        for p in DENY_PATTERNS:
            if p.search(norm_col(col)):
                raise LeakageError(f"allowlisted column {col!r} matches deny pattern {p.pattern!r}")
    if w4_columns is None:
        return []
    return sorted(set(allow) & (set(w4_columns) - {"pid"}))


@dataclass
class ProfileSchema:
    allow: dict[str, str]
    options: dict[str, list[str]]      # short name -> allowed values (from catalogue or data)

    def keys(self) -> list[str]:
        return list(self.allow.values())


class ProfileDecodingError(RuntimeError):
    pass


def _clean_text(o) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", str(o))).strip()


def _norm_label(o) -> str:
    return _clean_text(o).replace("’", "'").replace("–", "-").replace("—", "-").lower()


def options_from_catalog(cat: list[dict] | None, qid: str) -> tuple[list[str] | None, str]:
    """Options for ``qid`` from the ONE catalogue entry whose QuestionID == qid and whose csv_columns
    contain qid (and, when present, source == 'wave1_3_persona_json'). Returns (options, provenance).
    Zero or several matching entries -> (None, reason): never a guess."""
    if not cat:
        return None, "no catalogue"
    hits = [d for d in cat if d.get("QuestionID") == qid and qid in (d.get("csv_columns") or [qid])]
    if len(hits) > 1:
        hits = [d for d in hits if d.get("source", "wave1_3_persona_json") == "wave1_3_persona_json"]
    if len(hits) != 1:
        return None, f"{len(hits)} catalogue entries for {qid}"
    opts = hits[0].get("Options")
    if isinstance(opts, dict):
        opts = [opts[k] for k in sorted(opts, key=lambda x: (not str(x).isdigit(), int(x) if str(x).isdigit() else 0, str(x)))]
    if not isinstance(opts, list) or not opts:
        return None, f"catalogue entry for {qid} has no Options"
    opts = [_clean_text(o) for o in opts]
    if len({_norm_label(o) for o in opts}) != len(opts):
        return None, f"duplicate option labels for {qid}"
    return opts, f"catalogue QuestionID={qid}, csv_columns, source={hits[0].get('source')}"


def verify_field_decoding(codes: pd.Series, labels: pd.Series | None, options: list[str] | None,
                          min_share: float = 0.99) -> tuple[dict[str, str], dict]:
    """Infer code -> option label for ONE field from pid-aligned independent label text (raw W1 labels).

    codes/labels: Series indexed by pid (strings; '' = missing). No positional (1-based) guessing:
    a code is mapped only if >= min_share of its labelled cells carry the same label and that label is
    one of the catalogue Options. Report contains counts only (no person-level values)."""
    codes = codes.fillna("").astype(str).str.strip()
    rep: dict = {"n_pids": int(len(codes)), "n_code_missing": int((codes == "").sum())}
    present = sorted({c for c in codes if c}, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else 0, x))
    rep["codes_seen"] = present
    rep["codes_consecutive_1_to_k"] = present == [str(i) for i in range(1, len(present) + 1)]
    rep["labels_numeric_text"] = bool(options) and all(re.fullmatch(r"\d+", o or "") for o in options[:-1])
    if options is None:
        rep.update(verdict="BLOCKED", reason="no unambiguous catalogue Options")
        return {}, rep
    if labels is None:
        rep.update(verdict="BLOCKED", reason="no independent label source (raw W1 labels file absent)")
        return {}, rep
    lab = labels.reindex(codes.index).fillna("").astype(str).map(_clean_text)
    opt_norm = {_norm_label(o): o for o in options}
    both = (codes != "") & (lab != "")
    rep["n_code_present_label_missing"] = int(((codes != "") & (lab == "")).sum())
    rep["n_label_present_code_missing"] = int(((codes == "") & (lab != "")).sum())
    rep["n_label_not_in_options"] = int((both & ~lab.map(_norm_label).isin(opt_norm)).sum())
    rep["n_pid_without_label_row"] = int((~codes.index.isin(labels.index)).sum())
    rep["n_compared"] = int(both.sum())
    mapping, ambiguous = {}, []
    for c in present:
        g = lab[both & (codes == c)].map(_norm_label)
        if g.empty:
            continue
        top, share = g.value_counts().index[0], float(g.value_counts(normalize=True).iloc[0])
        if share >= min_share and top in opt_norm:
            mapping[c] = opt_norm[top]
        else:
            ambiguous.append(c)
    unmapped = [c for c in present if c not in mapping and c not in ambiguous]
    rep["ambiguous_codes"] = ambiguous
    rep["unmapped_codes"] = unmapped
    rep["non_injective"] = len(set(mapping.values())) != len(mapping)
    agree = sum(int((lab[both & (codes == c)].map(_norm_label) == _norm_label(v)).sum()) for c, v in mapping.items())
    rep["n_agree"] = int(agree)
    rep["mapping"] = mapping
    problems = [k for k in ("n_code_present_label_missing", "n_label_present_code_missing", "n_label_not_in_options",
                            "n_pid_without_label_row") if rep[k]]
    if ambiguous or unmapped or rep["non_injective"] or problems or rep["n_compared"] == 0:
        rep.update(verdict="BLOCKED", reason="; ".join(
            [f"ambiguous codes {ambiguous}"] * bool(ambiguous) + [f"unmapped codes {unmapped}"] * bool(unmapped)
            + ["two codes map to one label"] * rep["non_injective"] + problems + ["nothing to compare"] * (rep["n_compared"] == 0)))
    else:
        rep.update(verdict="OK", reason="")
    return mapping, rep


def default_w1_label_column(qid: str) -> str:
    """Export tag of a W1 demographic in the raw labels file: QID11 -> Q11 (external Colab audit 18 Dec 2026:
    raw wave_1_labels_anonymized.csv uses Q11..Q24). Configurable; never inferred from position."""
    m = re.fullmatch(r"QID(\d+)", qid)
    return f"Q{m.group(1)}" if m else qid


def raw_label_series(raw_labels: pd.DataFrame | None, importids: dict | None, qid: str,
                     tag: str | None = None) -> tuple[pd.Series | None, str]:
    """Label text for qid from the raw W1 labels export.

    Column = the configured export tag (default QID11 -> Q11). If the file carries a Qualtrics ImportId row,
    the ImportId of that column must be qid; if the tag is absent, the unique column whose ImportId is qid is
    used. Disagreement between the two, or zero/several candidates -> None (field BLOCKED), never a guess."""
    if raw_labels is None:
        return None, "absent"
    tag = tag or default_w1_label_column(qid)
    by_id = [c for c, i in (importids or {}).items() if i == qid and c in raw_labels.columns]
    if tag in raw_labels.columns:
        imp = (importids or {}).get(tag, "")
        if imp and imp != qid:
            return None, f"column {tag!r} has ImportId {imp!r}, expected {qid!r}"
        col, how = tag, f"export tag {tag!r}" + (f" (ImportId {qid} confirmed)" if imp == qid else " (no ImportId row)")
    elif len(by_id) == 1:
        col, how = by_id[0], f"ImportId {qid} -> column {by_id[0]!r} (tag {tag!r} absent)"
    else:
        return None, f"tag {tag!r} absent and {len(by_id)} columns with ImportId {qid}"
    if raw_labels["pid"].duplicated().any():
        return None, "duplicate TWIN_ID in raw W1 labels"
    return raw_labels.set_index("pid")[col], f"raw W1 labels {how}"


def codes_complete_mask(w13: pd.DataFrame, allow: dict[str, str] | None = None) -> pd.Series:
    """pid -> True if every allowlisted field has a non-empty code (decoding-independent)."""
    allow = dict(allow or DEFAULT_ALLOWLIST)
    w = w13.set_index("pid")[list(allow)].fillna("").astype(str)
    return (w.apply(lambda c: c.str.strip()) != "").all(axis=1)


def build_profiles(w13: pd.DataFrame, allow: dict[str, str] | None = None,
                   catalog: list[dict] | None = None, w4_columns: list[str] | None = None,
                   raw_w1_labels: pd.DataFrame | None = None, raw_w1_importids: dict | None = None,
                   w1_label_columns: dict[str, str] | None = None) -> tuple[pd.DataFrame, ProfileSchema, dict]:
    """pid-indexed profiles with VERIFIED decoded labels only; a field whose decoding is not verified
    is all-None. Returns (profiles, schema, decoding_report). ``decoding_report['all_ok']`` gates LLM runs.
    ``decoding_report['codes_complete_pids']`` (non-empty code on every field) is outcome-free and
    decoding-independent: it is what frame completeness and eligibility use."""
    allow = dict(allow or DEFAULT_ALLOWLIST)
    check_allowlist(allow, w4_columns)
    missing = [c for c in allow if c not in w13.columns]
    if missing:
        raise KeyError(f"allowlisted columns missing from W1-3 file: {missing}")
    if w13["pid"].duplicated().any():
        raise ValueError("duplicate pid in W1-3 file")
    w = w13.set_index("pid")
    out = pd.DataFrame(index=w.index)
    options, fields = {}, {}
    for qid, short in allow.items():
        opts, prov = options_from_catalog(catalog, qid)
        labels, lprov = raw_label_series(raw_w1_labels, raw_w1_importids, qid, (w1_label_columns or {}).get(qid))
        mapping, rep = verify_field_decoding(w[qid], labels, opts)
        rep.update(field=short, options_source=prov, label_source=lprov)
        fields[qid] = rep
        ok = rep["verdict"] == "OK"
        out[short] = [mapping.get(str(v).strip()) if ok else None for v in w[qid].values]
        options[short] = opts or []
    codes_ok = codes_complete_mask(w13, allow)
    report = {"fields": fields, "all_ok": all(f["verdict"] == "OK" for f in fields.values()),
              "n_fields_ok": sum(f["verdict"] == "OK" for f in fields.values()), "n_fields": len(fields),
              "codes_complete_pids": int(codes_ok.sum())}
    return out, ProfileSchema(allow=allow, options=options), report


def check_no_product_names(text: str, names: list[str]) -> None:
    low = text.lower()
    for nm in names:
        if nm and nm.lower() in low:
            raise LeakageError(f"profile text mentions a target product: {nm[:40]}")


def profile_to_text(p: dict) -> str:
    txt = "\n".join(f"- {k.replace('_', ' ')}: {v if v not in (None, '') else 'not reported'}" for k, v in p.items())
    if FORBIDDEN_PROFILE_TEXT.search(txt):
        raise LeakageError("profile text contains purchase/price content")
    return txt


def profile_key(p: dict) -> str:
    return json.dumps({k: p.get(k) for k in sorted(p)}, sort_keys=True)
