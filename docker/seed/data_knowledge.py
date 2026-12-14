"""
seed/data_knowledge.py
──────────────────────
Mock data for db_knowledge.

Collections:
  - documents: RAG knowledge base documents

Each document has a list of keywords used for mock retrieval scoring.
Edit this file to add domain-specific documents for your testing scenarios.
Re-run seed.py to apply changes.
"""

DOCUMENTS = [
    {
        "document_id": "doc001",
        "number": "KB0020001",
        "title": "VPN Troubleshooting Guide",
        "content": (
            "This guide covers common VPN connectivity issues.\n\n"
            "Issue: Cannot connect after OS update.\n"
            "Resolution: Clear VPN credentials, reinstall the VPN client, "
            "reconnect via corporate SSO portal.\n\n"
            "Issue: VPN connects but no internal resources accessible.\n"
            "Resolution: Check split-tunnel configuration. Contact Network Operations "
            "if the routing table appears incorrect."
        ),
        "source": "IT Runbook v3.2",
        "category": "network",
        "keywords": ["vpn", "connect", "network", "tunnel", "credentials"],
        "score_base": 0.92,
    },
    {
        "document_id": "doc002",
        "number": "KB0020002",
        "title": "Email Client Known Issues",
        "content": (
            "Email client crash on startup:\n"
            "Root cause: Corrupted local cache file after forced update.\n"
            "Fix: End the email client process in Task Manager. Delete the local "
            "cache file from the application data folder. Relaunch.\n\n"
            "Email client hangs when opening attachments:\n"
            "Fix: Disable hardware acceleration in the application settings."
        ),
        "source": "Application Support Wiki",
        "category": "software",
        "keywords": ["email", "crash", "startup", "attachment", "cache"],
        "score_base": 0.90,
    },
    {
        "document_id": "doc003",
        "number": "KB0020003",
        "title": "Printer Setup and Driver Management",
        "content": (
            "Adding a network printer:\n"
            "1. Open Settings > Printers & Scanners > Add a printer.\n"
            "2. If not discovered automatically, use 'Add manually' with IP address.\n\n"
            "Driver issues:\n"
            "1. Uninstall via Device Manager.\n"
            "2. Download driver from vendor site (HP, Canon, Epson).\n"
            "3. Install as Administrator.\n"
            "4. Restart Print Spooler service."
        ),
        "source": "Hardware Support Runbook",
        "category": "hardware",
        "keywords": ["printer", "driver", "print", "spooler", "hardware", "install"],
        "score_base": 0.88,
    },
    {
        "document_id": "doc004",
        "number": "KB0020004",
        "title": "Account Access and Password Policy",
        "content": (
            "Self-service password reset: available via the IT self-service portal.\n"
            "Requires employee ID and registered mobile number.\n\n"
            "Account lockout policy: 5 failed attempts triggers a 15-minute lockout.\n"
            "After lockout, use self-service portal or contact IT Service Desk.\n\n"
            "MFA enrollment: required for all remote access — see the IT portal."
        ),
        "source": "IT Security Policy v2.1",
        "category": "access",
        "keywords": [
            "password",
            "access",
            "login",
            "locked",
            "account",
            "mfa",
            "reset",
        ],
        "score_base": 0.93,
    },
    {
        "document_id": "doc005",
        "number": "KB0020005",
        "title": "Security Incident Response Procedure",
        "content": (
            "Suspected malware or phishing:\n"
            "1. Disconnect device from network immediately.\n"
            "2. Do NOT shut down the device — preserve forensic state.\n"
            "3. Call Security Operations on the internal hotline.\n"
            "4. Do not attempt to clean or remove malware yourself.\n\n"
            "Phishing email received:\n"
            "Forward to the security team inbox then delete."
        ),
        "source": "Security Operations Playbook v4.0",
        "category": "security",
        "keywords": [
            "security",
            "malware",
            "virus",
            "phishing",
            "breach",
            "incident",
            "threat",
        ],
        "score_base": 0.95,
    },
]
