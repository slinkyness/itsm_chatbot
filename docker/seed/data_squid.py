"""
seed/data_squid.py
────────────────────────
Mock data for db_squid. Each collection here corresponds to one Squid
"configName" (the Squid API (https://docs.arc46.io/squid/usage/api-call)).

Collections:
  - routing_table  -- L1/L2 -> assignment_group routing data: the 83
                       product/component pairs of the linux_bugs corpus
                       (data/cleaned/linux_bugs/label_encoded_vocab.json,
                       assignment group = the product), which
                       agent/nodes.py checks predicted pairs against, plus
                       five illustrative helpdesk rows. Collection name is a
                       placeholder until the real
                       cfg.squid.routing_config_name is known -- see the
                       migration plan's open items.
  - groups         -- replaces the former docker/seed/data_tickets.py::GROUPS
                       (group-level fields only, no per-group member roster --
                       TicketsClient.get_group_members() was retired outright,
                       not migrated). Collection name is a placeholder until
                       the real cfg.squid.group_config_name is known.

Edit this file to change what the mock Squid server returns.
Re-run seed.py to apply changes.
"""

ROUTING_TABLE = [
    {"sys_id": "rt001", "l1": "Network", "l2": "VPN", "assignment_group": "Network Operations"},
    {"sys_id": "rt002", "l1": "Software", "l2": "Email", "assignment_group": "Application Support"},
    {"sys_id": "rt003", "l1": "Hardware", "l2": "Printer", "assignment_group": "Hardware Support"},
    {"sys_id": "rt004", "l1": "Access", "l2": "Password", "assignment_group": "IT Service Desk"},
    {"sys_id": "rt005", "l1": "Security", "l2": "Phishing", "assignment_group": "Security Operations"},
    # Deliberately no entry for e.g. l1="Network"/l2="Printer" -- an L1/L2
    # combination not listed here is a detectable routing mismatch.
]


def _bug_route(sys_id: str, product: str, component: str) -> dict:
    return {"sys_id": sys_id, "l1": product, "l2": component, "assignment_group": product}


# Every product/component combination that occurs in the linux_bugs corpus
# (label_encoded_vocab.json, "<l1>[CONCAT]<l2>"). A combination of a predicted
# product and a predicted component that is not listed here is not a valid
# routing; tests/agent/test_routing_check.py keeps this list equal to the vocab.
ROUTING_TABLE += [
    _bug_route("rt100", "ACPI", "ACPICA-Core"),
    _bug_route("rt101", "ACPI", "BIOS"),
    _bug_route("rt102", "ACPI", "Config-Interrupts"),
    _bug_route("rt103", "ACPI", "Config-Other"),
    _bug_route("rt104", "ACPI", "EC"),
    _bug_route("rt105", "ACPI", "Other"),
    _bug_route("rt106", "ACPI", "Power-Battery"),
    _bug_route("rt107", "ACPI", "Power-Off"),
    _bug_route("rt108", "ACPI", "Power-Processor"),
    _bug_route("rt109", "ACPI", "Power-Sleep-Wake"),
    _bug_route("rt110", "ACPI", "Power-Thermal"),
    _bug_route("rt111", "ACPI", "Power-Video"),
    _bug_route("rt112", "Alternate Trees", "mm"),
    _bug_route("rt113", "Documentation", "man-pages"),
    _bug_route("rt114", "Drivers", "Bluetooth"),
    _bug_route("rt115", "Drivers", "Console/Framebuffers"),
    _bug_route("rt116", "Drivers", "Flash/Memory Technology Devices"),
    _bug_route("rt117", "Drivers", "Hardware Monitoring"),
    _bug_route("rt118", "Drivers", "I2C"),
    _bug_route("rt119", "Drivers", "IEEE1394"),
    _bug_route("rt120", "Drivers", "Input Devices"),
    _bug_route("rt121", "Drivers", "MMC/SD"),
    _bug_route("rt122", "Drivers", "Network"),
    _bug_route("rt123", "Drivers", "Other"),
    _bug_route("rt124", "Drivers", "PCI"),
    _bug_route("rt125", "Drivers", "PCMCIA"),
    _bug_route("rt126", "Drivers", "Platform"),
    _bug_route("rt127", "Drivers", "Serial"),
    _bug_route("rt128", "Drivers", "Sound(ALSA)"),
    _bug_route("rt129", "Drivers", "Staging"),
    _bug_route("rt130", "Drivers", "USB"),
    _bug_route("rt131", "Drivers", "Video(AGP)"),
    _bug_route("rt132", "Drivers", "Video(DRI - Intel)"),
    _bug_route("rt133", "Drivers", "Video(DRI - non Intel)"),
    _bug_route("rt134", "Drivers", "Video(Other)"),
    _bug_route("rt135", "Drivers", "network-wireless"),
    _bug_route("rt136", "File System", "CIFS"),
    _bug_route("rt137", "File System", "NFS"),
    _bug_route("rt138", "File System", "Other"),
    _bug_route("rt139", "File System", "ReiserFS"),
    _bug_route("rt140", "File System", "VFS"),
    _bug_route("rt141", "File System", "XFS"),
    _bug_route("rt142", "File System", "btrfs"),
    _bug_route("rt143", "File System", "ext4"),
    _bug_route("rt144", "File System", "f2fs"),
    _bug_route("rt145", "IO/Storage", "Block Layer"),
    _bug_route("rt146", "IO/Storage", "IDE"),
    _bug_route("rt147", "IO/Storage", "LVM2/DM"),
    _bug_route("rt148", "IO/Storage", "MD"),
    _bug_route("rt149", "IO/Storage", "Other"),
    _bug_route("rt150", "IO/Storage", "SCSI"),
    _bug_route("rt151", "IO/Storage", "Serial ATA"),
    _bug_route("rt152", "Linux", "Kernel"),
    _bug_route("rt153", "Memory Management", "Other"),
    _bug_route("rt154", "Memory Management", "Page Allocator"),
    _bug_route("rt155", "Memory Management", "Sanitizers"),
    _bug_route("rt156", "Memory Management", "Slab Allocator"),
    _bug_route("rt157", "Networking", "IPV4"),
    _bug_route("rt158", "Networking", "IPV6"),
    _bug_route("rt159", "Networking", "Netfilter/Iptables"),
    _bug_route("rt160", "Networking", "Other"),
    _bug_route("rt161", "Networking", "Wireless"),
    _bug_route("rt162", "Other", "Bug Tracker"),
    _bug_route("rt163", "Other", "Configuration"),
    _bug_route("rt164", "Other", "Modules"),
    _bug_route("rt165", "Other", "Other"),
    _bug_route("rt166", "Platform Specific/Hardware", "ARM"),
    _bug_route("rt167", "Platform Specific/Hardware", "PPC-32"),
    _bug_route("rt168", "Platform Specific/Hardware", "PPC-64"),
    _bug_route("rt169", "Platform Specific/Hardware", "i386"),
    _bug_route("rt170", "Platform Specific/Hardware", "x86-64"),
    _bug_route("rt171", "Power Management", "Hibernation/Suspend"),
    _bug_route("rt172", "Power Management", "Other"),
    _bug_route("rt173", "Power Management", "cpufreq"),
    _bug_route("rt174", "Process Management", "Other"),
    _bug_route("rt175", "Process Management", "Scheduler"),
    _bug_route("rt176", "Timers", "Other"),
    _bug_route("rt177", "Tools", "Other"),
    _bug_route("rt178", "Tools", "Trace-cmd/Kernelshark"),
    _bug_route("rt179", "Tools", "libcap"),
    _bug_route("rt180", "Virtualization", "kvm"),
    _bug_route("rt181", "v4l-dvb", "dvb-usb"),
    _bug_route("rt182", "v4l-dvb", "webcam"),
]

GROUPS = [
    {
        "sys_id": "g001",
        "name": "IT Service Desk",
        "description": "First-line IT support for all employees",
        "manager": "Alice Müller",
        "email": "servicedesk@company.com",
        "type": "itil",
        "active": True,
    },
    {
        "sys_id": "g002",
        "name": "Network Operations",
        "description": "Manages all network infrastructure issues",
        "manager": "Bob Fischer",
        "email": "netops@company.com",
        "type": "itil",
        "active": True,
    },
    {
        "sys_id": "g003",
        "name": "Application Support",
        "description": "Handles software and application issues",
        "manager": "Clara Huber",
        "email": "appsupport@company.com",
        "type": "itil",
        "active": True,
    },
    {
        "sys_id": "g004",
        "name": "Hardware Support",
        "description": "Physical hardware repairs and replacements",
        "manager": "Eva Bauer",
        "email": "hardware@company.com",
        "type": "itil",
        "active": True,
    },
    {
        "sys_id": "g005",
        "name": "Security Operations",
        "description": "Handles security incidents and vulnerabilities",
        "manager": "David Keller",
        "email": "secops@company.com",
        "type": "security",
        "active": True,
    },
]
