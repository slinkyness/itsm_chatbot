"""
seed/data_model.py
──────────────────
Mock data for db_model.

Collections:
  - routing_rules: keyword → category + assignment_group + confidence
                      The prediction service uses this to classify incoming text.

Edit this file to add new keywords, change routing targets, or adjust confidence.
Re-run seed.py to apply changes.
"""

ROUTING_RULES = [
    # Network
    {
        "keyword": "vpn",
        "category": "network",
        "assignment_group": "Network Operations",
        "confidence": 0.91,
    },
    {
        "keyword": "wifi",
        "category": "network",
        "assignment_group": "Network Operations",
        "confidence": 0.87,
    },
    {
        "keyword": "network",
        "category": "network",
        "assignment_group": "Network Operations",
        "confidence": 0.85,
    },
    {
        "keyword": "internet",
        "category": "network",
        "assignment_group": "Network Operations",
        "confidence": 0.83,
    },
    {
        "keyword": "firewall",
        "category": "network",
        "assignment_group": "Network Operations",
        "confidence": 0.88,
    },
    # Software / Application
    {
        "keyword": "outlook",
        "category": "software",
        "assignment_group": "Application Support",
        "confidence": 0.89,
    },
    {
        "keyword": "crash",
        "category": "software",
        "assignment_group": "Application Support",
        "confidence": 0.79,
    },
    {
        "keyword": "software",
        "category": "software",
        "assignment_group": "Application Support",
        "confidence": 0.82,
    },
    {
        "keyword": "email",
        "category": "software",
        "assignment_group": "Application Support",
        "confidence": 0.84,
    },
    {
        "keyword": "teams",
        "category": "software",
        "assignment_group": "Application Support",
        "confidence": 0.86,
    },
    {
        "keyword": "excel",
        "category": "software",
        "assignment_group": "Application Support",
        "confidence": 0.85,
    },
    # Hardware
    {
        "keyword": "printer",
        "category": "hardware",
        "assignment_group": "Hardware Support",
        "confidence": 0.87,
    },
    {
        "keyword": "laptop",
        "category": "hardware",
        "assignment_group": "Hardware Support",
        "confidence": 0.84,
    },
    {
        "keyword": "keyboard",
        "category": "hardware",
        "assignment_group": "Hardware Support",
        "confidence": 0.81,
    },
    {
        "keyword": "monitor",
        "category": "hardware",
        "assignment_group": "Hardware Support",
        "confidence": 0.83,
    },
    {
        "keyword": "mouse",
        "category": "hardware",
        "assignment_group": "Hardware Support",
        "confidence": 0.80,
    },
    {
        "keyword": "hardware",
        "category": "hardware",
        "assignment_group": "Hardware Support",
        "confidence": 0.82,
    },
    # Access / Identity
    {
        "keyword": "password",
        "category": "access",
        "assignment_group": "IT Service Desk",
        "confidence": 0.95,
    },
    {
        "keyword": "access",
        "category": "access",
        "assignment_group": "IT Service Desk",
        "confidence": 0.88,
    },
    {
        "keyword": "login",
        "category": "access",
        "assignment_group": "IT Service Desk",
        "confidence": 0.86,
    },
    {
        "keyword": "locked",
        "category": "access",
        "assignment_group": "IT Service Desk",
        "confidence": 0.90,
    },
    {
        "keyword": "account",
        "category": "access",
        "assignment_group": "IT Service Desk",
        "confidence": 0.84,
    },
    # Security
    {
        "keyword": "security",
        "category": "security",
        "assignment_group": "Security Operations",
        "confidence": 0.93,
    },
    {
        "keyword": "virus",
        "category": "security",
        "assignment_group": "Security Operations",
        "confidence": 0.91,
    },
    {
        "keyword": "malware",
        "category": "security",
        "assignment_group": "Security Operations",
        "confidence": 0.94,
    },
    {
        "keyword": "phishing",
        "category": "security",
        "assignment_group": "Security Operations",
        "confidence": 0.96,
    },
    {
        "keyword": "breach",
        "category": "security",
        "assignment_group": "Security Operations",
        "confidence": 0.95,
    },
]

# Fallback returned when no keyword matches
FALLBACK_PREDICTION = {
    "predicted_category": "general",
    "predicted_assignment_group": "IT Service Desk",
    "confidence": 0.50,
    "matched_keyword": None,
}
