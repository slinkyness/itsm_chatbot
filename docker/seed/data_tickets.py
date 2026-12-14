"""
seed/data_ticket.py
────────────────────────
Mock data for db_ticket.

Collections:
  - incidents  (shaped against the ticketing system's Incident REST API)
  - kb_articles

The former `groups`/`users` collections (backing TicketsClient.get_groups()/
get_group_members()) have moved to seed/data_squid.py's GROUPS fixture --
group listing is now Squid-backed (a decision of the ITSM-integration
contract migration); per-group member/roster lookup was retired
outright with no replacement, since it's not a real use case here.

Edit this file to change what the mock Ticketing server returns.
Re-run seed.py to apply changes.
"""

from datetime import datetime, timedelta, timezone


def _now(offset_hours: int = 0) -> str:
    dt = datetime.now(timezone.utc) + timedelta(hours=offset_hours)
    return dt.isoformat()


INCIDENTS = [
    {
        "incidentId": "inc001",
        "number": "INC0010001",
        "partnerId": "SystemX",
        "partnerIncidentId": "bot-session-001",
        "channel": "vendor",
        "short_description": "Cannot connect to VPN after Windows update",
        "description": "VPN client fails to authenticate since the 22H2 update.",
        "location": None,
        "cmdb_ci": None,
        "causing_ci": None,
        "state": 2,  # In progress
        "opened_at": _now(-8),
        "sys_updated_on": _now(-2),
        "resolved_at": None,
        "opened_by": {"first_name": "John", "last_name": "Doe", "user_name": "john.doe"},
        "assignment_group": {"description": "Manages all network infrastructure issues", "name": "Network Operations"},
        "attachments": [],
        "worknotes": [
            {
                "element": "work_notes",
                "sys_created_by": "integration.bot",
                "sys_created_on": _now(-8),
                "sys_id": "j001",
                "value": "[Bot] User confirmed: Windows 11 build 22H2. Issue started after 08:00 update.",
            },
            {
                "element": "work_notes",
                "sys_created_by": "jane.smith",
                "sys_created_on": _now(-2),
                "sys_id": "j002",
                "value": "Checked VPN gateway logs — authentication timeout on user token. Escalated to network team.",
            },
        ],
    },
    {
        "incidentId": "inc002",
        "number": "INC0010002",
        "partnerId": "SystemX",
        "partnerIncidentId": "bot-session-002",
        "channel": "vendor",
        "short_description": "Outlook crashes on startup",
        "description": "Application closes immediately after splash screen.",
        "location": None,
        "cmdb_ci": None,
        "causing_ci": None,
        "state": 1,  # New
        "opened_at": _now(-4),
        "sys_updated_on": _now(-1),
        "resolved_at": None,
        "opened_by": {"first_name": "Jane", "last_name": "Smith", "user_name": "jane.smith"},
        "assignment_group": {"description": "Handles software and application issues", "name": "Application Support"},
        "attachments": [],
        "worknotes": [
            {
                "element": "work_notes",
                "sys_created_by": "integration.bot",
                "sys_created_on": _now(-4),
                "sys_id": "j003",
                "value": "[Bot] User reported crash on startup. No error code visible.",
            },
        ],
    },
    {
        "incidentId": "inc003",
        "number": "INC0010003",
        "partnerId": "SystemX",
        "partnerIncidentId": "bot-session-003",
        "channel": "vendor",
        "short_description": "Printer not detected in office 3B",
        "description": "HP LaserJet does not appear in device list after driver update.",
        "location": None,
        "cmdb_ci": None,
        "causing_ci": None,
        "state": 6,  # Resolved
        "opened_at": _now(-24),
        "sys_updated_on": _now(-3),
        "resolved_at": _now(-3),
        "opened_by": {"first_name": "Alex", "last_name": "Weber", "user_name": "alex.weber"},
        "assignment_group": {"description": "Physical hardware repairs and replacements", "name": "Hardware Support"},
        "attachments": [],
        "worknotes": [
            {
                "element": "work_notes",
                "sys_created_by": "eva.bauer",
                "sys_created_on": _now(-3),
                "sys_id": "j004",
                "value": "Driver reinstalled successfully.",
            },
        ],
    },
    {
        # Exercises state=8 (Cancelled) -- the one enum value the pre-migration
        # code never covered.
        "incidentId": "inc004",
        "number": "INC0010004",
        "partnerId": "SystemX",
        "partnerIncidentId": "bot-session-004",
        "channel": "vendor",
        "short_description": "Duplicate ticket -- same issue as INC0010001",
        "description": "User re-reported the VPN issue already tracked under INC0010001.",
        "location": None,
        "cmdb_ci": None,
        "causing_ci": None,
        "state": 8,  # Cancelled
        "opened_at": _now(-6),
        "sys_updated_on": _now(-5),
        "resolved_at": None,
        "opened_by": {"first_name": "David", "last_name": "Keller", "user_name": "david.keller"},
        "assignment_group": {"description": "Manages all network infrastructure issues", "name": "Network Operations"},
        "attachments": [],
        "worknotes": [
            {
                "element": "work_notes",
                "sys_created_by": "integration.bot",
                "sys_created_on": _now(-5),
                "sys_id": "j005",
                "value": "Cancelled as duplicate of INC0010001.",
            },
        ],
    },
]

KB_ARTICLES = [
    {
        "sys_id": "kb001",
        "number": "KB0010001",
        "short_description": "How to reset your VPN connection",
        "text": (
            "Step 1: Disconnect from VPN client.\n"
            "Step 2: Clear stored credentials from credential manager.\n"
            "Step 3: Reconnect using corporate SSO.\n"
            "If issue persists, contact Network Operations."
        ),
        "kb_category": "Network",
        "workflow_state": "published",
        "active": True,
        "view_count": 142,
        "sys_updated_on": _now(-720),
    },
    {
        "sys_id": "kb002",
        "number": "KB0010002",
        "short_description": "Outlook not opening on Windows 11",
        "text": (
            "1. Open Task Manager and end all OUTLOOK.EXE processes.\n"
            "2. Navigate to %APPDATA%\\Microsoft\\Outlook.\n"
            "3. Delete the .ost file.\n"
            "4. Relaunch Outlook — it will rebuild the cache."
        ),
        "kb_category": "Software",
        "workflow_state": "published",
        "active": True,
        "view_count": 89,
        "sys_updated_on": _now(-1440),
    },
    {
        "sys_id": "kb003",
        "number": "KB0010003",
        "short_description": "Printer driver reinstall guide",
        "text": (
            "1. Open Device Manager and uninstall the printer driver.\n"
            "2. Download the latest driver from the vendor site.\n"
            "3. Run the installer as Administrator.\n"
            "4. Restart the Print Spooler service (services.msc)."
        ),
        "kb_category": "Hardware",
        "workflow_state": "published",
        "active": True,
        "view_count": 57,
        "sys_updated_on": _now(-2160),
    },
    {
        "sys_id": "kb004",
        "number": "KB0010004",
        "short_description": "Password reset self-service portal guide",
        "text": (
            "Navigate to https://password.company.com.\n"
            "Enter your employee ID and answer the security questions.\n"
            "A reset link will be sent to your registered mobile number."
        ),
        "kb_category": "Access",
        "workflow_state": "published",
        "active": True,
        "view_count": 310,
        "sys_updated_on": _now(-480),
    },
]
