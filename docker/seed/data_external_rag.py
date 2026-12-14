"""
seed/data_external_rag.py
──────────────────────────
Mock data for db_external_rag: the SharePoint-shaped external RAG source
the agent's knowledge lookup queries, deliberately distinct
from data_knowledge.py's ITSM-contract documents (different field names:
title/path/summary, not document_id/title/content/source).

Collections:
  - documents: enterprise-search-style documents, each with a list of
                  keywords used for mock retrieval scoring (same
                  keyword-overlap approach docker/mock-knowledge/app.py uses).
Edit this file to add domain-specific documents for your testing scenarios.
Re-run seed.py to apply changes.
"""

DOCUMENTS = [
    {
        "title": "Remote Access Policy and VPN Setup",
        "path": "https://intranet.example.com/sites/it/SitePages/remote-access-policy.aspx",
        "summary": (
            "Covers the corporate VPN client install, split-tunnel configuration, "
            "and remote-access approval workflow for contractors and full-time staff."
        ),
        "keywords": ["vpn", "remote", "access", "policy", "tunnel"],
        "rank_base": 0.85,
    },
    {
        "title": "Onboarding Checklist — New Hire IT Setup",
        "path": "https://intranet.example.com/sites/hr/SitePages/onboarding-it-checklist.aspx",
        "summary": (
            "Step-by-step checklist for provisioning a new hire's laptop, email "
            "account, VPN credentials, and required software licenses."
        ),
        "keywords": ["onboarding", "setup", "laptop", "email", "account", "new hire"],
        "rank_base": 0.80,
    },
    {
        "title": "Software License Request Process",
        "path": "https://intranet.example.com/sites/it/SitePages/software-license-requests.aspx",
        "summary": (
            "How to request a new software license, expected approval turnaround, "
            "and which licenses are pre-approved for self-service installation."
        ),
        "keywords": ["software", "license", "install", "request", "approval"],
        "rank_base": 0.82,
    },
    {
        "title": "Mobile Device Management (MDM) Enrollment Guide",
        "path": "https://intranet.example.com/sites/it/SitePages/mdm-enrollment.aspx",
        "summary": (
            "Enrolling a personal or company phone into MDM, required for corporate "
            "email access on mobile — covers both iOS and Android."
        ),
        "keywords": ["mobile", "phone", "mdm", "enrollment", "device", "email"],
        "rank_base": 0.78,
    },
]
