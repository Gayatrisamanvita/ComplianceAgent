"""
Report Styles - Color schemes and styling for PDF reports.
"""
from reportlab.lib.colors import HexColor, Color


class ReportStyles:
    """Styling constants for PDF reports."""
    
    # Primary colors
    PRIMARY = HexColor("#1E40AF")     # Dark Blue
    SECONDARY = HexColor("#3B82F6")   # Blue
    ACCENT = HexColor("#8B5CF6")      # Purple
    
    # Status colors
    CRITICAL = HexColor("#EF4444")    # Red
    HIGH = HexColor("#F97316")        # Orange
    MEDIUM = HexColor("#EAB308")      # Yellow
    LOW = HexColor("#22C55E")         # Green
    INFO = HexColor("#3B82F6")        # Blue
    
    # Status background colors (lighter)
    CRITICAL_BG = HexColor("#FEE2E2")
    HIGH_BG = HexColor("#FFEDD5")
    MEDIUM_BG = HexColor("#FEF3C7")
    LOW_BG = HexColor("#DCFCE7")
    INFO_BG = HexColor("#DBEAFE")
    
    # Text colors
    TEXT_PRIMARY = HexColor("#1E293B")
    TEXT_SECONDARY = HexColor("#64748B")
    TEXT_LIGHT = HexColor("#FFFFFF")
    
    # Background colors
    BG_WHITE = HexColor("#FFFFFF")
    BG_LIGHT = HexColor("#F8FAFC")
    BG_DARK = HexColor("#1E293B")
    
    # Table colors
    TABLE_HEADER = HexColor("#1E40AF")
    TABLE_ROW_ALT = HexColor("#F1F5F9")
    TABLE_BORDER = HexColor("#E2E8F0")
    
    # Pass/Fail colors
    PASS = HexColor("#22C55E")
    FAIL = HexColor("#EF4444")
    WARNING = HexColor("#F97316")
    
    @classmethod
    def get_severity_color(cls, severity: str) -> Color:
        """Get color for severity level."""
        severity_map = {
            "CRITICAL": cls.CRITICAL,
            "HIGH": cls.HIGH,
            "MEDIUM": cls.MEDIUM,
            "LOW": cls.LOW,
        }
        return severity_map.get(severity.upper(), cls.INFO)
    
    @classmethod
    def get_severity_bg(cls, severity: str) -> Color:
        """Get background color for severity level."""
        severity_map = {
            "CRITICAL": cls.CRITICAL_BG,
            "HIGH": cls.HIGH_BG,
            "MEDIUM": cls.MEDIUM_BG,
            "LOW": cls.LOW_BG,
        }
        return severity_map.get(severity.upper(), cls.INFO_BG)
    
    @classmethod
    def get_status_color(cls, status: str) -> Color:
        """Get color for status."""
        status_map = {
            "PASS": cls.PASS,
            "FAIL": cls.FAIL,
            "WARNING": cls.WARNING,
            "GOOD": cls.PASS,
            "BAD": cls.FAIL,
        }
        return status_map.get(status.upper(), cls.INFO)
    
    @classmethod
    def get_score_color(cls, score: float) -> Color:
        """Get color based on score (0-10)."""
        if score >= 8:
            return cls.PASS
        elif score >= 5:
            return cls.WARNING
        else:
            return cls.FAIL
