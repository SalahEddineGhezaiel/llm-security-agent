-- Structured security data for the Data agent (query_sql tool). Built by `python -m src.data.seed` from the CSV files
-- in src/data/seed/. Read-only at runtime (src/data/query.py). Pages refer to owasp-llm-top10-2026.pdf, which the RAG
-- index also holds (pages 10-57); Appendix A (pages 58-105) is only here.

-- The ten OWASP Top 10 for LLM Applications 2026 risks.
CREATE TABLE owasp_llm_risks (
    id         TEXT PRIMARY KEY CHECK (id GLOB 'LLM[0-1][0-9]'), -- 'LLM01' ... 'LLM10'
    name       TEXT NOT NULL,                                     -- 'Prompt Injection'
    summary    TEXT NOT NULL,                                     -- one or two sentences, our own words
    page_start INTEGER NOT NULL,                                  -- the risk's entry in the PDF
    page_end   INTEGER NOT NULL CHECK (page_end >= page_start)
);

-- OWASP's mapping of each risk to nine external frameworks (Appendix A, "Related Framework Mappings").
CREATE TABLE framework_mappings (
    id           INTEGER PRIMARY KEY,
    risk_id      TEXT NOT NULL REFERENCES owasp_llm_risks (id),
    framework    TEXT NOT NULL CHECK (framework IN (
                     'ASI',        -- OWASP Top 10 for Agentic Applications 2026
                     'DSGAI',      -- OWASP GenAI Data Security 2026 v1.0
                     'ATLAS',      -- MITRE ATLAS v2026.06 tactics
                     'ATT&CK',     -- MITRE ATT&CK v19.1 Enterprise tactics
                     'CWE',        -- MITRE CWE 4.20 weaknesses
                     'NIST-600-1', -- NIST AI 600-1 Generative AI Profile risk categories
                     'NIST-RMF',   -- NIST AI RMF (AI 100-1) categories
                     'AICM',       -- CSA AI Controls Matrix v1.1 control domains
                     'AIVSS'       -- OWASP AIVSS v0.8 agentic AI core security risks
                 )),
    element_id   TEXT,              -- 'ASI01', 'DSGAI12', 'AML.TA0004', 'TA0001', 'CWE-1427', 'MEASURE 1', 'AIS',
                                    -- 'AIVSS-10'; NULL for NIST-600-1, whose categories have no ids
    element_name TEXT NOT NULL,     -- 'Initial Access', 'Data Privacy'
    level        TEXT NOT NULL CHECK (level IN ('primary', 'supporting')),
                                    -- primary: central to the risk; supporting: contributes
    relevance    TEXT NOT NULL,     -- OWASP's one-sentence reason why the element applies
    page         INTEGER NOT NULL   -- PDF page of the row
);

-- Real, public LLM security incidents and research demonstrations, each with a checked source.
CREATE TABLE incidents (
    id         INTEGER PRIMARY KEY,
    title      TEXT NOT NULL,
    year       INTEGER NOT NULL CHECK (year BETWEEN 2016 AND 2026), -- year it happened or was disclosed
    risk_id    TEXT NOT NULL REFERENCES owasp_llm_risks (id),     -- main OWASP 2026 risk (our mapping, one per incident)
    technique  TEXT NOT NULL CHECK (technique IN (
                   'direct prompt injection', 'indirect prompt injection', 'jailbreak', 'prompt extraction',
                   'training data extraction', 'data poisoning', 'malicious model or package',
                   'unsafe output execution', 'unsafe autonomous action', 'hallucination', 'resource abuse',
                   'data exposure'
               )),
    kind       TEXT NOT NULL CHECK (kind IN (
                   'incident', -- happened to a live product or its users
                   'research'  -- demonstrated by researchers, usually disclosed and fixed
               )),
    target     TEXT NOT NULL,     -- product or system affected
    summary    TEXT NOT NULL,     -- one or two sentences, our own words
    source_url TEXT NOT NULL CHECK (source_url LIKE 'https://%')
);
