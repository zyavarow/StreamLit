"""
PubMed Paper Bulk Downloader
-----------------------------
Downloads open-access research papers by PubMed ID from:
  - PubMed Central (PMC) Open Access API
  - Europe PMC (fallback)

No API keys required. Free to use and share.

Run locally:
    pip install -r requirements.txt
    streamlit run paper_downloader_app.py

Deploy free (Streamlit Cloud):
    1. Push this file + requirements.txt to a GitHub repo
    2. Go to share.streamlit.io → connect your repo → deploy
    3. Share the URL with anyone
"""

import io
import re
import time
import tarfile
import urllib.request
import urllib.error
import zipfile
from datetime import datetime
from xml.etree import ElementTree as ET

import pandas as pd
import requests
import streamlit as st

# ─── API ENDPOINTS ────────────────────────────────────────────────────────────
PMC_ESUMMARY     = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
PMC_OA_API       = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
EUROPEPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPEPMC_PDF    = "https://europepmc.org/backend/ptpmcrender.fcgi"
BATCH_SIZE       = 200   # max PMIDs per NCBI request


# ─── PMID PARSING ─────────────────────────────────────────────────────────────

def parse_pmids(text: str) -> list[str]:
    """Extract unique numeric PMIDs from any formatted text input."""
    tokens = re.split(r"[\s,;|\t]+", text.strip())
    seen, pmids = set(), []
    for t in tokens:
        t = t.strip()
        if t.isdigit() and t not in seen:
            pmids.append(t)
            seen.add(t)
    return pmids


# ─── PMC FUNCTIONS ────────────────────────────────────────────────────────────

def get_pmcids(pmids: list[str]) -> dict[str, str]:
    """Batch-fetch PMC IDs for a list of PMIDs. Returns {pmid: pmcid}."""
    pmcid_map = {}
    for i in range(0, len(pmids), BATCH_SIZE):
        batch = pmids[i : i + BATCH_SIZE]
        try:
            r = requests.get(
                PMC_ESUMMARY,
                params={"db": "pubmed", "id": ",".join(batch), "retmode": "json"},
                timeout=30,
            )
            r.raise_for_status()
            data = r.json().get("result", {})
            for uid, art in data.items():
                if uid == "uids":
                    continue
                for aid in art.get("articleids", []):
                    if aid["idtype"] == "pmc":
                        pmcid_map[uid] = aid["value"]
        except Exception:
            pass
        time.sleep(0.35)
    return pmcid_map


def get_pmc_download_url(pmcid: str):
    """Query the PMC OA API for a PDF or TGZ download link."""
    if not pmcid.startswith("PMC"):
        pmcid = "PMC" + pmcid
    r = requests.get(PMC_OA_API, params={"id": pmcid}, timeout=20)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    for link in root.iter("link"):
        if link.attrib.get("format") == "pdf":
            return "pdf", link.attrib["href"]
    for link in root.iter("link"):
        if link.attrib.get("format") == "tgz":
            return "tgz", link.attrib["href"]
    return None


def fetch_bytes(url: str) -> bytes:
    """Download a URL to bytes (handles both http and ftp)."""
    if url.startswith("ftp://"):
        with urllib.request.urlopen(url, timeout=60) as resp:
            return resp.read()
    r = requests.get(url, stream=True, timeout=90)
    r.raise_for_status()
    buf = io.BytesIO()
    for chunk in r.iter_content(chunk_size=8192):
        buf.write(chunk)
    return buf.getvalue()


def pdf_from_tgz(data: bytes) -> bytes | None:
    """Pull the first PDF out of a .tgz archive."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            if member.name.endswith(".pdf"):
                f = tar.extractfile(member)
                if f:
                    return f.read()
    return None


# ─── EUROPE PMC FUNCTIONS ─────────────────────────────────────────────────────

def europepmc_lookup(pmid: str):
    """
    Search Europe PMC for a PMID.
    Returns (pmcid, is_open_access) or (None, False).
    """
    try:
        r = requests.get(
            EUROPEPMC_SEARCH,
            params={
                "query":      f"EXT_ID:{pmid} SRC:MED",
                "format":     "json",
                "resulttype": "core",
                "pageSize":   1,
            },
            timeout=20,
        )
        r.raise_for_status()
        results = r.json().get("resultList", {}).get("result", [])
        if results:
            pmcid = results[0].get("pmcid", "")
            is_oa = results[0].get("isOpenAccess", "N") == "Y"
            return pmcid or None, is_oa
    except Exception:
        pass
    return None, False


def europepmc_pdf(pmcid: str) -> bytes | None:
    """Download a PDF from Europe PMC using a PMC ID."""
    if not pmcid:
        return None
    clean = pmcid.replace("PMC", "")
    try:
        r = requests.get(
            EUROPEPMC_PDF,
            params={"accid": f"PMC{clean}", "blobtype": "pdf"},
            timeout=90,
            allow_redirects=True,
        )
        ct = r.headers.get("content-type", "")
        if r.status_code == 200 and "pdf" in ct:
            return r.content
    except Exception:
        pass
    return None


# ─── CORE DOWNLOAD LOOP ───────────────────────────────────────────────────────

def run_downloads(
    pmids: list[str],
    use_pmc: bool,
    use_europepmc: bool,
    progress_bar,
    status_box,
    live_table,
) -> tuple[bytes, pd.DataFrame]:
    """
    Download papers for all PMIDs, updating Streamlit widgets live.
    Returns (zip_bytes, log_dataframe).
    """
    total     = len(pmids)
    log       = []
    zip_buf   = io.BytesIO()
    UPDATE_EVERY = 5   # refresh live table every N papers

    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:

        # ── Step 1: Batch-fetch PMC IDs (fast, one API call per 200)
        pmcid_map = {}
        if use_pmc:
            status_box.info(f"Step 1/2 — Fetching PMC IDs for {total} papers…")
            pmcid_map = get_pmcids(pmids)
            n_pmc = len(pmcid_map)
            status_box.info(
                f"Step 1/2 — Done. {n_pmc} of {total} papers have PMC records."
            )

        # ── Step 2: Download each paper
        status_box.info("Step 2/2 — Downloading papers…")

        for idx, pmid in enumerate(pmids):
            pct  = (idx + 1) / total
            progress_bar.progress(pct, text=f"Paper {idx+1} of {total}")

            pdf_bytes   = None
            source      = ""
            fail_reason = ""

            # ── Try PMC ──────────────────────────────────────────────────────
            if use_pmc and pmid in pmcid_map:
                pmcid      = pmcid_map[pmid]
                pmcid_full = pmcid if pmcid.startswith("PMC") else "PMC" + pmcid
                try:
                    result = get_pmc_download_url(pmcid)
                    if result:
                        fmt, url = result
                        data = fetch_bytes(url)
                        if fmt == "pdf":
                            pdf_bytes = data
                        elif fmt == "tgz":
                            pdf_bytes = pdf_from_tgz(data)
                        if pdf_bytes:
                            source = f"PMC ({pmcid_full})"
                        else:
                            fail_reason = "PMC: file found but no PDF inside archive"
                    else:
                        fail_reason = "PMC: no download link (may be subscription only)"
                except Exception as e:
                    fail_reason = f"PMC error: {e}"
                time.sleep(0.35)

            elif use_pmc and pmid not in pmcid_map:
                fail_reason = "PMC: no PMC record"

            # ── Try Europe PMC (fallback or primary) ─────────────────────────
            if pdf_bytes is None and use_europepmc:
                try:
                    epmc_pmcid, is_oa = europepmc_lookup(pmid)
                    if epmc_pmcid:
                        pdf_bytes = europepmc_pdf(epmc_pmcid)
                        if pdf_bytes:
                            source = f"Europe PMC ({epmc_pmcid})"
                        else:
                            fail_reason += " | Europe PMC: record found but PDF unavailable"
                    else:
                        fail_reason += " | Europe PMC: no record found"
                except Exception as e:
                    fail_reason += f" | Europe PMC error: {e}"
                time.sleep(0.35)

            # ── Record result ─────────────────────────────────────────────────
            if pdf_bytes:
                fname = f"{pmid}.pdf"
                zf.writestr(fname, pdf_bytes)
                log.append({
                    "PMID":     pmid,
                    "Status":   "Downloaded",
                    "Source":   source,
                    "Filename": fname,
                    "Notes":    "",
                })
            else:
                log.append({
                    "PMID":     pmid,
                    "Status":   "Not Available",
                    "Source":   "",
                    "Filename": "",
                    "Notes":    fail_reason.lstrip(" |").strip(),
                })

            # ── Refresh live table every UPDATE_EVERY papers ──────────────────
            if (idx + 1) % UPDATE_EVERY == 0 or (idx + 1) == total:
                df_so_far = pd.DataFrame(log)
                n_ok  = (df_so_far["Status"] == "Downloaded").sum()
                n_bad = (df_so_far["Status"] == "Not Available").sum()
                live_table.dataframe(
                    df_so_far.style.apply(
                        lambda col: [
                            "background-color: #d4edda" if v == "Downloaded"
                            else "background-color: #f8d7da" if v == "Not Available"
                            else ""
                            for v in col
                        ],
                        subset=["Status"],
                    ),
                    use_container_width=True,
                    height=min(400, 60 + 35 * len(df_so_far)),
                )
                status_box.info(
                    f"Step 2/2 — {idx+1}/{total} processed · "
                    f"✅ {n_ok} downloaded · ❌ {n_bad} not available"
                )

    zip_buf.seek(0)
    return zip_buf.getvalue(), pd.DataFrame(log)


# ─── STREAMLIT UI ─────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="PubMed Bulk Paper Downloader",
        page_icon="📄",
        layout="wide",
    )

    # ── Header
    st.title("📄 PubMed Bulk Paper Downloader")
    st.caption(
        "Download open-access research papers by PubMed ID. "
        "Sources: **PubMed Central (PMC)** and **Europe PMC**. "
        "No account or API key needed."
    )

    # ── Sidebar
    with st.sidebar:
        st.header("⚙️ Sources")
        use_pmc       = st.checkbox("PubMed Central (PMC)", value=True)
        use_europepmc = st.checkbox("Europe PMC (fallback)", value=True)
        st.caption(
            "PMC is tried first for every paper. "
            "Europe PMC is used if PMC doesn't have it. "
            "Both only provide **open-access** papers."
        )
        st.divider()
        st.header("ℹ️ About")
        st.caption(
            "Papers behind paywalls will be logged as *Not Available*. "
            "Only freely available full-text PDFs are downloaded."
        )
        st.caption(
            "**Large lists** (500+ papers) can take 30–90 minutes. "
            "Keep this browser tab open while it runs."
        )
        st.divider()
        st.caption("Built for the Cure VCP Disease research community.")

    # ── Input section
    st.subheader("1. Enter PubMed IDs")
    tab_paste, tab_upload = st.tabs(["✏️ Paste PMIDs", "📂 Upload file"])

    pmid_text = ""

    with tab_paste:
        pmid_text = st.text_area(
            "PMIDs",
            placeholder=(
                "Paste one PMID per line, or comma/space/tab separated:\n\n"
                "38762759\n34739333\n32025036\n..."
            ),
            height=220,
            label_visibility="collapsed",
        )

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload a plain text file with one PMID per line",
            type=["txt", "csv", "tsv"],
            label_visibility="collapsed",
        )
        if uploaded:
            pmid_text = uploaded.read().decode("utf-8", errors="ignore")
            st.success(f"File loaded: **{uploaded.name}**")

    # ── Parse and preview
    pmids = parse_pmids(pmid_text) if pmid_text else []

    if pmids:
        col_a, col_b = st.columns([1, 3])
        with col_a:
            st.metric("PMIDs detected", len(pmids))
        with col_b:
            with st.expander("Preview first 50 PMIDs"):
                st.write(", ".join(pmids[:50]) + ("  …and more" if len(pmids) > 50 else ""))
    elif pmid_text and pmid_text.strip():
        st.warning("No valid PMIDs found. PMIDs are plain numbers, e.g. `38762759`.")

    # ── Go button
    st.subheader("2. Download")
    go = st.button(
        f"⬇️  Download {len(pmids)} Paper{'s' if len(pmids) != 1 else ''}",
        type="primary",
        disabled=len(pmids) == 0,
    )

    if go:
        if not use_pmc and not use_europepmc:
            st.error("Please enable at least one source in the sidebar.")
            st.stop()

        st.divider()
        st.subheader("3. Progress")
        st.info(
            f"Downloading up to **{len(pmids)} papers**. "
            "Keep this tab open — large lists can take a while."
        )

        progress_bar = st.progress(0, text="Starting…")
        status_box   = st.empty()
        live_table   = st.empty()

        zip_bytes, log_df = run_downloads(
            pmids, use_pmc, use_europepmc,
            progress_bar, status_box, live_table,
        )

        progress_bar.progress(1.0, text="Complete!")

        # ── Summary
        n_ok   = (log_df["Status"] == "Downloaded").sum()
        n_fail = (log_df["Status"] == "Not Available").sum()
        st.success(
            f"Done! **{n_ok} paper{'s' if n_ok != 1 else ''} downloaded**, "
            f"{n_fail} not available as open access."
        )

        # ── Download buttons
        st.subheader("4. Get your files")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label=f"📦  Download ZIP ({n_ok} PDFs)",
                data=zip_bytes,
                file_name=f"papers_{ts}.zip",
                mime="application/zip",
                type="primary",
                use_container_width=True,
                disabled=n_ok == 0,
            )
        with dl2:
            st.download_button(
                label="📋  Download Results Log (CSV)",
                data=log_df.to_csv(index=False),
                file_name=f"download_log_{ts}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        if n_ok == 0:
            st.warning(
                "No papers downloaded. This usually means none of the PMIDs "
                "have open-access versions available in PMC or Europe PMC."
            )

        # ── Full results table
        st.subheader("Results")
        ok_df   = log_df[log_df["Status"] == "Downloaded"]
        fail_df = log_df[log_df["Status"] == "Not Available"]

        result_tab1, result_tab2 = st.tabs([
            f"✅ Downloaded ({n_ok})",
            f"❌ Not Available ({n_fail})",
        ])
        with result_tab1:
            if not ok_df.empty:
                st.dataframe(ok_df[["PMID", "Source", "Filename"]], use_container_width=True)
            else:
                st.caption("No papers were downloaded.")
        with result_tab2:
            if not fail_df.empty:
                st.dataframe(fail_df[["PMID", "Notes"]], use_container_width=True)
            else:
                st.caption("All papers were downloaded successfully!")


if __name__ == "__main__":
    main()
