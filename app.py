"""
Meta-Compliance Audit Agent - Streamlit Application
A sophisticated multi-agent system for compliance auditing.
"""
import streamlit as st
import tempfile
from pathlib import Path
from datetime import datetime
import time
import sys
import os

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import NVIDIA_API_KEY, OUTPUT_DIR, COMPLIANCE_TYPES
from agents.input_parser import InputParserAgent
from agents.router_agent import RouterAgent
from agents.controller_agent import ControllerAgent
from agents.judge_agent import JudgeAgent
from agents.compliance import COMPLIANCE_AGENTS
from reports.pdf_generator import PDFReportGenerator
from reports.annotated_pdf import AnnotatedPDFGenerator

# Page config
st.set_page_config(
    page_title="Compliance Audit Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium look - LIGHT theme with DARK text
st.markdown("""
<style>

/* ===== Global Theme - LIGHT background ===== */
.stApp {
    background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
    color: #1e293b;
    font-family: 'Inter', sans-serif;
}

/* ===== Headings - DARK ===== */
h1, h2, h3, h4, h5, h6 {
    color: #1e293b !important;
    font-weight: 600;
    letter-spacing: 0.3px;
}

/* ===== Text - DARK ===== */
p, span, label, .stMarkdown, div {
    color: #334155 !important;
    line-height: 1.6;
}

/* ===== Sidebar - Light grey ===== */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #e2e8f0 0%, #cbd5e1 100%);
    border-right: 1px solid #94a3b8;
}

section[data-testid="stSidebar"] * {
    color: #1e293b !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #0f172a !important;
}

/* ===== Cards ===== */
.metric-card {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 18px;
    padding: 22px;
    margin: 12px 0;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
}

/* ===== Status Badges ===== */
.status-pass {
    background: linear-gradient(135deg, #22c55e, #16a34a);
    color: #ffffff;
    padding: 6px 18px;
    border-radius: 999px;
    font-weight: 600;
}

.status-fail {
    background: linear-gradient(135deg, #ef4444, #b91c1c);
    color: #ffffff;
    padding: 6px 18px;
    border-radius: 999px;
    font-weight: 600;
}

.status-warning {
    background: linear-gradient(135deg, #f59e0b, #d97706);
    color: #ffffff;
    padding: 6px 18px;
    border-radius: 999px;
    font-weight: 600;
}

/* ===== Score Display ===== */
.score-display {
    font-size: 72px;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 24px 0;
}

/* ===== Framework Tags ===== */
.framework-badge {
    background: linear-gradient(135deg, #2563eb, #3b82f6);
    color: #ffffff;
    padding: 6px 14px;
    border-radius: 10px;
    margin: 4px;
    font-size: 13px;
    font-weight: 500;
    display: inline-block;
}

/* ===== Severity ===== */
.severity-critical { color: #dc2626 !important; font-weight: 700; }
.severity-high { color: #ea580c !important; font-weight: 700; }
.severity-medium { color: #ca8a04 !important; font-weight: 700; }
.severity-low { color: #16a34a !important; font-weight: 700; }

/* ===== File Upload ===== */
.uploadedFile {
    background: #ffffff;
    border: 2px dashed #3b82f6;
    border-radius: 14px;
}

/* ===== Buttons ===== */
.stButton > button {
    background: linear-gradient(135deg, #2563eb, #4f46e5);
    color: #ffffff;
    border: none;
    border-radius: 14px;
    padding: 12px 32px;
    font-weight: 600;
    transition: all 0.25s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 30px rgba(37,99,235,0.35);
}

/* ===== Progress Bar ===== */
.stProgress > div > div {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
}

/* ===== Expander ===== */
.streamlit-expanderHeader {
    background: #ffffff;
    border-radius: 10px;
    border: 1px solid #cbd5e1;
    color: #1e293b !important;
}

/* ===== Tables ===== */
.dataframe {
    background: #ffffff !important;
    color: #1e293b !important;
    border-radius: 12px;
}

/* ===== Inputs ===== */
.stTextInput input,
.stTextArea textarea,
.stSelectbox select {
    background-color: #ffffff !important;
    color: #1e293b !important;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
}

/* ===== Metrics ===== */
[data-testid="stMetricValue"] {
    color: #1e293b !important;
    font-weight: 600;
}

[data-testid="stMetricLabel"] {
    color: #64748b !important;
}

/* ===== Checkbox ===== */
.stCheckbox label {
    color: #1e293b !important;
}

</style>
""", unsafe_allow_html=True)



def init_session_state():
    """Initialize session state variables."""
    defaults = {
        'audit_complete': False,
        'reports': [],
        'judgment': None,
        'parsed_data': None,
        'detected_frameworks': [],
        'processing': False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_header():
    """Render the application header."""
    col1, col2, col3 = st.columns([1, 3, 1])
    
    with col2:
        st.markdown("""
        <div style='text-align: center; padding: 20px 0;'>
            <h1 style='font-size: 42px; margin-bottom: 10px;'>
                🛡️ Meta-Compliance Audit Agent
            </h1>
            <p style='color: #94a3b8; font-size: 18px;'>
                AI-Powered Multi-Framework Compliance Analysis
            </p>
        </div>
        """, unsafe_allow_html=True)


def render_sidebar():
    """Render sidebar with settings."""
    with st.sidebar:
        api_key = NVIDIA_API_KEY
        
        st.markdown("---")
        
        # Framework selection
        st.markdown("### 📋 Compliance Frameworks")
        selected_frameworks = []
        
        for framework in COMPLIANCE_TYPES:
            if st.checkbox(framework, value=True, key=f"fw_{framework}"):
                selected_frameworks.append(framework)
        
        st.markdown("---")
        
        # About section
        st.markdown("### ℹ️ About")
        st.markdown("""
        <div style='font-size: 12px; color: #94a3b8;'>
            <p>Supported frameworks:</p>
            <ul>
                <li>HIPAA - Healthcare</li>
                <li>GDPR - Data Protection</li>
                <li>OSHA - Workplace Safety</li>
                <li>PCI-DSS - Payment Cards</li>
                <li>ISO 27001 - Info Security</li>
                <li>NIST CSF - Cybersecurity</li>
                <li>Airworthiness - FAA/DGCA/EASA/CAA</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        return api_key, selected_frameworks


def render_file_upload():
    """Render file upload section."""
    st.markdown("### 📁 Upload Documents")
    
    uploaded_files = st.file_uploader(
        "Drop your files here (PDF, CSV)",
        type=['pdf', 'csv'],
        accept_multiple_files=True,
        help="Upload internal communications, patient records, payment reports, etc."
    )
    
    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} file(s) uploaded:**")
        for f in uploaded_files:
            icon = "📄" if f.name.endswith('.pdf') else "📊"
            st.markdown(f"{icon} {f.name} ({f.size / 1024:.1f} KB)")
    
    return uploaded_files


def process_audit(files, api_key, selected_frameworks):
    """Run the compliance audit pipeline - each file processed separately."""
    st.session_state.processing = True
    
    progress = st.progress(0)
    status = st.empty()
    
    try:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        # Process each file through the complete pipeline
        def process_single_file(file_data, api_key):
            """Process a single file through: Parse → Route → Agents → Results"""
            filename = file_data['name']
            file_bytes = file_data['bytes']
            
            # Step 1: Parse this file
            parser = InputParserAgent(api_key=api_key)
            parsed = parser.process([file_data])
            
            # Step 2: Route this file's content to compliance frameworks
            router = RouterAgent(api_key=api_key)
            routing = router.process(parsed)
            
            detected = routing.get('applicable_frameworks', [])
            
            # If no frameworks detected, use LLM to identify
            if not detected:
                from agents.compliance import GenericComplianceAgent
                content = parsed.get('combined_content', '')[:3000]
                detector = GenericComplianceAgent(framework_name="Unknown", api_key=api_key)
                if detector.llm:
                    try:
                        detect_prompt = f"""Analyze this document and identify what compliance framework or standard it relates to.

DOCUMENT CONTENT:
{content}

Return ONLY the name of the compliance framework/standard this document is about.
Examples: "ISO 14001", "ISO 9001", "SOC 2", "COBIT", "ITIL", "SOX", "PCI-DSS", "HIPAA", etc.

If you cannot determine the specific framework, return "General Compliance".

Response (just the framework name):"""
                        framework_name = detector.invoke_llm(detect_prompt, "You are a compliance expert. Identify the compliance framework.")
                        framework_name = framework_name.strip().strip('"').strip("'")
                        detected = [framework_name]
                    except:
                        detected = ["General Compliance"]
                else:
                    detected = ["General Compliance"]
            
            # Step 3: Run compliance agents for this file
            file_reports = []
            for framework in detected:
                from agents.compliance import get_compliance_agent
                agent = get_compliance_agent(framework, api_key=api_key)
                report = agent.process(parsed)
                report['source_file'] = filename  # Track source file
                file_reports.append(report)
            
            # Get images from this file
            file_images = []
            for doc in parsed.get('documents', []):
                if hasattr(doc, 'images'):
                    file_images.extend(doc.images)
            
            return {
                'filename': filename,
                'file_bytes': file_bytes,
                'parsed': parsed,
                'frameworks': detected,
                'reports': file_reports,
                'images': file_images
            }
        
        # Prepare file data
        status.markdown("🔍 **Processing files...**")
        file_data_list = []
        for f in files:
            file_data_list.append({
                "name": f.name,
                "bytes": f.read()
            })
            f.seek(0)
        
        progress.progress(10)
        
        # Process files in parallel
        all_file_results = []
        
        if len(file_data_list) > 1:
            status.markdown(f"🔄 **Processing {len(file_data_list)} files in parallel...**")
            with ThreadPoolExecutor(max_workers=min(len(file_data_list), 4)) as executor:
                futures = {executor.submit(process_single_file, fd, api_key): fd['name'] for fd in file_data_list}
                
                completed = 0
                for future in as_completed(futures):
                    filename = futures[future]
                    try:
                        result = future.result()
                        all_file_results.append(result)
                        completed += 1
                        progress.progress(10 + int(50 * completed / len(file_data_list)))
                        status.markdown(f"✅ **{filename}** analyzed ({completed}/{len(file_data_list)})")
                    except Exception as e:
                        st.warning(f"Error processing {filename}: {e}")
        else:
            # Single file - process directly
            status.markdown(f"🔍 **Analyzing {file_data_list[0]['name']}...**")
            result = process_single_file(file_data_list[0], api_key)
            all_file_results.append(result)
            progress.progress(60)
        
        # Collect all reports for judge
        all_reports = []
        all_frameworks = set()
        for fr in all_file_results:
            all_reports.extend(fr['reports'])
            all_frameworks.update(fr['frameworks'])
        
        st.session_state.detected_frameworks = list(all_frameworks)
        st.session_state.reports = all_reports
        
        # Step 4: Controller quality check (on all reports)
        status.markdown("✅ **Quality control check...**")
        progress.progress(70)
        
        controller = ControllerAgent(api_key=api_key)
        qc_result = controller.process({"reports": all_reports})
        
        # Step 5: Judge final validation (on all reports)
        status.markdown("⚖️ **Final validation...**")
        progress.progress(80)
        
        judge = JudgeAgent(api_key=api_key)
        judgment = judge.process({"reports": all_reports})
        st.session_state.judgment = judgment
        
        # Step 6: Generate reports
        status.markdown("📝 **Generating reports...**")
        progress.progress(90)
        
        output_dir = OUTPUT_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Collect all images for the consolidated report
        all_image_blocks = []
        for fr in all_file_results:
            all_image_blocks.extend(fr['images'])
        
        # Generate consolidated PDF report (for all files)
        pdf_gen = PDFReportGenerator()
        report_path = output_dir / "compliance_audit_report.pdf"
        pdf_gen.generate_report(judgment, all_reports, report_path, image_blocks=all_image_blocks)
        
        # Generate individual PDF reports for each file
        per_file_report_paths = []
        for fr in all_file_results:
            file_base_name = Path(fr['filename']).stem
            file_report_path = output_dir / f"report_{file_base_name}.pdf"
            
            # Collect violations and recommendations from this file's reports
            file_violations = []
            file_recommendations = []
            for report in fr['reports']:
                file_violations.extend(report.get('violations', []))
                file_recommendations.extend(report.get('recommendations', []))
            
            # Calculate score and status
            avg_score = sum(r.get('overall_score', 0) for r in fr['reports']) / max(len(fr['reports']), 1)
            
            if avg_score >= 8:
                file_status = 'PASS'
            elif avg_score >= 5:
                file_status = 'WARNING'
            else:
                file_status = 'FAIL'
            
            # Build framework scores dict
            framework_scores = {}
            for report in fr['reports']:
                fw = report.get('framework', 'Unknown')
                framework_scores[fw] = report.get('overall_score', 0)
            
            # Count violations
            violation_counts = {
                'critical': sum(1 for v in file_violations if v.get('severity') == 'CRITICAL'),
                'high': sum(1 for v in file_violations if v.get('severity') == 'HIGH'),
                'medium': sum(1 for v in file_violations if v.get('severity') == 'MEDIUM'),
                'low': sum(1 for v in file_violations if v.get('severity') == 'LOW'),
                'total': len(file_violations)
            }
            
            # Create comprehensive file judgment (matching what PDF generator expects)
            file_judgment = {
                # Title page fields
                'overall_score': avg_score,
                'verdict': file_status,
                'summary': f"Compliance audit for {fr['filename']}",
                'frameworks_checked': fr['frameworks'],
                
                # Report quality fields (used by _create_validation_summary)
                'final_score': avg_score,
                'final_status': file_status,
                'approved': avg_score >= 7 and violation_counts['critical'] == 0,
                
                # Framework scores
                'framework_scores': framework_scores,
                
                # Violation counts
                'total_violations': violation_counts,
                'violation_counts': violation_counts,
                
                # Executive summary (used by _create_executive_summary)
                'validation_notes': f"This report covers compliance analysis of {fr['filename']} against {', '.join(fr['frameworks'])} framework(s). Found {len(file_violations)} total violations.",
                'cross_framework_issues': [],
                
                # Recommendations (used by _create_recommendations)
                'recommendations': file_recommendations[:10] if file_recommendations else [
                    f"Address all {violation_counts['critical']} critical violations immediately." if violation_counts['critical'] > 0 else "Maintain current compliance practices.",
                    f"Review {violation_counts['high']} high-severity issues." if violation_counts['high'] > 0 else "Document compliance procedures.",
                    "Conduct regular compliance audits."
                ]
            }
            
            pdf_gen.generate_report(file_judgment, fr['reports'], file_report_path, image_blocks=fr['images'])
            per_file_report_paths.append(file_report_path)
            print(f"[DEBUG] Generated per-file report: {file_report_path}")
        
        # Generate annotated PDFs - each file gets ONLY its own violations
        annotated_paths = []
        annotator = AnnotatedPDFGenerator()
        
        for fr in all_file_results:
            if fr['filename'].endswith('.pdf'):
                annotated_path = output_dir / f"annotated_{fr['filename']}"
                
                # Get violations ONLY from this file's reports
                file_violations = []
                for report in fr['reports']:
                    file_violations.extend(report.get('violations', []))
                
                print(f"[DEBUG] Annotating {fr['filename']}: {len(file_violations)} violations, {len(fr['images'])} images")
                
                annotator.create_annotated_pdf(
                    fr['file_bytes'],
                    file_violations,  # Only this file's violations
                    annotated_path,
                    image_blocks=fr['images']  # Only this file's images
                )
                annotated_paths.append(annotated_path)
        
        progress.progress(100)
        status.markdown("✅ **Audit complete!**")
        
        st.session_state.audit_complete = True
        st.session_state.report_path = report_path
        st.session_state.annotated_paths = annotated_paths
        st.session_state.per_file_report_paths = per_file_report_paths  # Individual file reports
        
        # Store per-file results for detailed view
        st.session_state.file_results = all_file_results
        
    except Exception as e:
        st.error(f"Error during audit: {str(e)}")
        raise e
    finally:
        st.session_state.processing = False


def render_results():
    """Render audit results."""
    if not st.session_state.audit_complete:
        return
    
    judgment = st.session_state.judgment
    reports = st.session_state.reports
    
    st.markdown("---")
    st.markdown("## 📊 Audit Results")
    
    # Score and status
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        score = judgment.get('final_score', 0)
        status = judgment.get('final_status', 'UNKNOWN')
        
        st.markdown(f"""
        <div class='metric-card' style='text-align: center;'>
            <div class='score-display'>{score}/10</div>
            <div class='status-{status.lower()}'>{status}</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Framework scores
    st.markdown("### 📈 Framework Scores")
    
    scores = judgment.get('framework_scores', {})
    cols = st.columns(len(scores) if scores else 1)
    
    for i, (framework, score) in enumerate(scores.items()):
        with cols[i]:
            color = "#22c55e" if score >= 8 else "#f97316" if score >= 5 else "#ef4444"
            st.markdown(f"""
            <div class='metric-card'>
                <div class='framework-badge'>{framework}</div>
                <div style='font-size: 32px; color: {color}; margin-top: 10px;'>{score}/10</div>
            </div>
            """, unsafe_allow_html=True)
    
    # Violations summary
    st.markdown("### ⚠️ Violations Summary")
    
    violations = judgment.get('total_violations', {})
    
    v_col1, v_col2, v_col3, v_col4 = st.columns(4)
    
    with v_col1:
        st.metric("🔴 Critical", violations.get('critical', 0))
    with v_col2:
        st.metric("🟠 High", violations.get('high', 0))
    with v_col3:
        st.metric("🟡 Medium", violations.get('medium', 0))
    with v_col4:
        st.metric("🟢 Low", violations.get('low', 0))
    
    # Judge Agent Findings
    st.markdown("### ⚖️ Judge Agent Findings")
    
    with st.expander("📋 View Judge Agent Analysis", expanded=True):
        # Validation notes
        validation_notes = judgment.get('validation_notes', '')
        if validation_notes:
            st.markdown("**Validation Notes:**")
            st.info(validation_notes)
        
        # Cross-framework issues
        cross_issues = judgment.get('cross_framework_issues', [])
        if cross_issues:
            st.markdown("**Cross-Framework Issues:**")
            for issue in cross_issues:
                st.warning(f"⚠️ {issue}")
        
        # Recommendations
        recommendations = judgment.get('recommendations', [])
        if recommendations:
            st.markdown("**Recommendations:**")
            for i, rec in enumerate(recommendations[:5], 1):
                st.markdown(f"{i}. {rec}")
        
        # Approval status
        approved = judgment.get('approved', False)
        if approved:
            st.success("✅ Audit Approved")
        else:
            st.error("❌ Audit Not Approved - Remediation Required")
    
    # Detailed violations table
    st.markdown("### 📋 Detailed Violations")
    
    all_violations = []
    for report in reports:
        for v in report.get('violations', []):
            all_violations.append({
                'Framework': report.get('framework'),
                'Severity': v.get('severity'),
                'Title': v.get('title'),
                'Section': v.get('section'),
                'Remedy': v.get('remedy', '')[:100]
            })
    
    if all_violations:
        import pandas as pd
        df = pd.DataFrame(all_violations)
        st.dataframe(df, use_container_width=True)
    else:
        st.success("No violations found! 🎉")
    
    # Download section
    st.markdown("### 📥 Download Reports")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**📊 Combined Report**")
        if hasattr(st.session_state, 'report_path') and st.session_state.report_path.exists():
            with open(st.session_state.report_path, 'rb') as f:
                st.download_button(
                    "📄 Download Combined Report",
                    f,
                    file_name="compliance_audit_report.pdf",
                    mime="application/pdf"
                )
    
    with col2:
        st.markdown("**📑 Per-File Reports**")
        if hasattr(st.session_state, 'per_file_report_paths'):
            for path in st.session_state.per_file_report_paths:
                if path.exists():
                    with open(path, 'rb') as f:
                        st.download_button(
                            f"📄 {path.name}",
                            f,
                            file_name=path.name,
                            mime="application/pdf",
                            key=f"pf_{path.name}"
                        )
    
    with col3:
        st.markdown("**📝 Annotated PDFs**")
        if hasattr(st.session_state, 'annotated_paths'):
            for path in st.session_state.annotated_paths:
                if path.exists():
                    with open(path, 'rb') as f:
                        st.download_button(
                            f"📝 {path.name}",
                            f,
                            file_name=path.name,
                            mime="application/pdf",
                            key=f"dl_{path.name}"
                        )
    
    # Framework details
    st.markdown("### 🔍 Framework Details")
    
    for report in reports:
        with st.expander(f"📋 {report.get('framework')} Details"):
            st.markdown(f"**Score:** {report.get('overall_score')}/10")
            st.markdown(f"**Status:** {report.get('status')}")
            st.markdown(f"**Summary:** {report.get('summary')}")
            
            if report.get('violations'):
                st.markdown("**Violations:**")
                for v in report.get('violations', []):
                    severity = v.get('severity', 'MEDIUM')
                    st.markdown(f"""
                    <div style='margin: 10px 0; padding: 10px; background: #1e293b; border-radius: 8px; border-left: 4px solid {"#ef4444" if severity == "CRITICAL" else "#f97316" if severity == "HIGH" else "#eab308" if severity == "MEDIUM" else "#22c55e"};'>
                        <strong class='severity-{severity.lower()}'>[{severity}]</strong> {v.get('title')}
                        <br><small>Section: {v.get('section')} | Remedy: {v.get('remedy', 'N/A')[:100]}</small>
                    </div>
                    """, unsafe_allow_html=True)


def main():
    """Main application entry point."""
    init_session_state()
    render_header()
    
    api_key, selected_frameworks = render_sidebar()
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_files = render_file_upload()
    
    with col2:
        st.markdown("### 🚀 Start Audit")
        
        if not api_key:
            st.warning("Please enter your NVIDIA API key in the sidebar.")
        
        if not selected_frameworks:
            st.warning("Please select at least one compliance framework.")
        
        audit_button = st.button(
            "🔍 Run Compliance Audit",
            disabled=not (uploaded_files and api_key and selected_frameworks),
            use_container_width=True
        )
        
        if audit_button:
            process_audit(uploaded_files, api_key, selected_frameworks)
    
    # Results
    render_results()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #64748b; padding: 20px;'>
        <p>Meta-Compliance Audit Agent v1.0 | Powered by NVIDIA AI</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
