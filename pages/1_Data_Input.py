import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, date
from utils.data_manager import DataManager

st.set_page_config(page_title="Data Input", page_icon="📊", layout="wide")

# Initialize session state
if 'data_manager' not in st.session_state:
    st.session_state.data_manager = DataManager()

st.title("📊 Project Data Input")
st.markdown("Enter construction project parameters and historical data for analysis.")

# Tabs for different input methods
tab1, tab2, tab3 = st.tabs(["➕ Add New Project", "📋 Bulk Upload", "📁 Current Data"])

with tab1:
    st.markdown("### New Project Entry")
    
    with st.form("project_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Project Information**")
            project_name = st.text_input("Project Name", placeholder="e.g., Downtown Office Complex")
            project_type = st.selectbox("Project Type", [
                "Commercial", "Residential", "Infrastructure", "Industrial", 
                "Healthcare", "Educational", "Mixed-use", "Other"
            ])
            location = st.text_input("Location", placeholder="City, State/Country")
            
            st.markdown("**Financial Parameters**")
            total_budget = st.number_input("Total Project Budget ($)", min_value=0, value=1000000, step=50000)
            contingency_budget = st.number_input("Contingency Budget ($)", min_value=0, value=int(total_budget * 0.1), step=10000)
            contingency_used = st.number_input("Contingency Actually Used ($)", min_value=0, value=0, step=1000)
        
        with col2:
            st.markdown("**Timeline & Team**")
            start_date = st.date_input("Project Start Date", value=date.today())
            planned_duration = st.number_input("Planned Duration (months)", min_value=1, value=12, step=1)
            actual_duration = st.number_input("Actual Duration (months)", min_value=0, value=0, step=1)
            team_size = st.number_input("Team Size", min_value=1, value=10, step=1)
            
            st.markdown("**Risk Register**")
            st.info("Add risk items below after filling out the project form.")
        
        # Project status
        project_status = st.selectbox("Project Status", [
            "Planning", "In Progress", "Completed", "On Hold", "Cancelled"
        ])
        
        # Additional notes
        notes = st.text_area("Additional Notes", placeholder="Any special considerations or notes about this project...")
        
        submitted = st.form_submit_button("Add Project", use_container_width=True)
        
        if submitted:
            # Calculate contingency used percentage
            contingency_used_percent = (contingency_used / contingency_budget * 100) if contingency_budget > 0 else 0
            
            # Create project data
            project_data = {
                'project_name': project_name,
                'project_type': project_type,
                'location': location,
                'total_budget': total_budget,
                'contingency_budget': contingency_budget,
                'contingency_used': contingency_used,
                'contingency_used_percent': contingency_used_percent,
                'start_date': start_date,
                'planned_duration': planned_duration,
                'actual_duration': actual_duration,
                'team_size': team_size,
                'project_status': project_status,
                'notes': notes,
                'project_risks': st.session_state.temp_risks.copy() if 'temp_risks' in st.session_state else [],
                'created_date': datetime.now()
            }
            
            # Add to data manager
            st.session_state.data_manager.add_project(project_data)
            
            # Clear temporary risks
            if 'temp_risks' in st.session_state:
                st.session_state.temp_risks = []
            
            st.success("✅ Project added successfully!")
            st.rerun()
    
    # Risk Register Management (Outside the form)
    st.markdown("### Risk Register for This Project")
    
    # Initialize temp_risks if not exists
    if 'temp_risks' not in st.session_state:
        st.session_state.temp_risks = []
    
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("➕ Add Risk Item", key="add_risk_btn"):
            st.session_state.temp_risks.append({
                'risk_id': f"R{len(st.session_state.temp_risks) + 1:03d}",
                'risk_description': '',
                'risk_owner': '',
                'risk_category': 'Technical',
                'cost_exposure': 0,
                'schedule_exposure': 0,
                'probability_score': 3,
                'impact_score': 3,
                'mitigation_actions': '',
                'risk_status': 'Open'
            })
            st.rerun()
    
    with col2:
        if len(st.session_state.temp_risks) > 0:
            st.info(f"{len(st.session_state.temp_risks)} risk(s) added to this project")
        else:
            st.info("No risks added yet. Click 'Add Risk Item' to start building the risk register.")
    
    # Risk Register Items
    if len(st.session_state.temp_risks) > 0:
        for i, risk in enumerate(st.session_state.temp_risks):
            with st.expander(f"Risk {risk['risk_id']}: {risk['risk_description'][:50] or 'New Risk'}...", expanded=False):
                col1, col2 = st.columns(2)
                
                with col1:
                    risk['risk_id'] = st.text_input("Risk ID", value=risk['risk_id'], key=f"risk_id_{i}")
                    risk['risk_description'] = st.text_area("Risk Description", value=risk['risk_description'], key=f"risk_desc_{i}", placeholder="Describe the risk or opportunity...")
                    risk['risk_owner'] = st.text_input("Risk Owner", value=risk['risk_owner'], key=f"risk_owner_{i}", placeholder="Person responsible")
                    risk['risk_category'] = st.selectbox("Category", [
                        "Technical", "Weather", "Financial", "Supplier", "Client", "Regulatory", "Safety", "Quality", "Other"
                    ], index=["Technical", "Weather", "Financial", "Supplier", "Client", "Regulatory", "Safety", "Quality", "Other"].index(risk['risk_category']), key=f"risk_cat_{i}")
                
                with col2:
                    risk['cost_exposure'] = st.number_input("Cost Exposure ($)", min_value=0, value=risk['cost_exposure'], step=1000, key=f"risk_cost_{i}")
                    risk['schedule_exposure'] = st.number_input("Schedule Impact (days)", min_value=0, value=risk['schedule_exposure'], step=1, key=f"risk_schedule_{i}")
                    
                    col2a, col2b = st.columns(2)
                    with col2a:
                        risk['probability_score'] = st.slider("Probability (1-5)", 1, 5, risk['probability_score'], key=f"risk_prob_{i}")
                    with col2b:
                        risk['impact_score'] = st.slider("Impact (1-5)", 1, 5, risk['impact_score'], key=f"risk_impact_{i}")
                    
                    # Calculate overall risk score
                    overall_score = risk['probability_score'] * risk['impact_score']
                    st.metric("Risk Score", f"{overall_score}/25", help="Probability × Impact")
                    
                    risk['risk_status'] = st.selectbox("Status", ["Open", "Mitigating", "Closed"], 
                                                      index=["Open", "Mitigating", "Closed"].index(risk['risk_status']), key=f"risk_status_{i}")
                
                risk['mitigation_actions'] = st.text_area("Mitigation Actions", value=risk['mitigation_actions'], key=f"risk_mitigation_{i}", placeholder="What actions are planned to mitigate this risk?")
                
                if st.button(f"🗑️ Remove Risk {risk['risk_id']}", key=f"remove_risk_{i}"):
                    st.session_state.temp_risks.pop(i)
                    st.rerun()

with tab2:
    st.markdown("### Bulk Data Upload")
    st.info("Upload a CSV file with multiple project records.")
    
    # Show expected format
    with st.expander("📋 Expected CSV Format"):
        st.markdown("""
        **For bulk upload, you can either:**
        1. Use the simple format (project data only) and add risks manually later
        2. Use the detailed format with embedded risk register data (advanced)
        
        **Simple Format (recommended):**
        """)
        
        sample_df = pd.DataFrame({
            'project_name': ['Sample Project 1', 'Sample Project 2'],
            'project_type': ['Commercial', 'Residential'],
            'location': ['New York, NY', 'Los Angeles, CA'],
            'total_budget': [1000000, 750000],
            'contingency_budget': [100000, 75000],
            'contingency_used': [85000, 60000],
            'planned_duration': [12, 8],
            'actual_duration': [14, 9],
            'team_size': [15, 8],
            'project_status': ['Completed', 'Completed'],
            'notes': ['Downtown office complex', 'Residential development']
        })
        st.dataframe(sample_df)
        
        st.markdown("""
        **Risk register data can be added manually after import using the individual project forms.**
        
        For advanced users, risk data can be included as JSON in a 'project_risks' column - see documentation for format.
        """)
    
    # File upload
    uploaded_file = st.file_uploader("Choose CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ File loaded successfully! Found {len(df)} records.")
            
            # Preview data
            st.markdown("### Data Preview")
            st.dataframe(df.head())
            
            if st.button("Import Data", type="primary"):
                # Process and add data
                for _, row in df.iterrows():
                    contingency_used_percent = (row['contingency_used'] / row['contingency_budget'] * 100) if row['contingency_budget'] > 0 else 0
                    
                    # Handle risk register data
                    project_risks = []
                    if 'project_risks' in row and pd.notna(row['project_risks']):
                        try:
                            # Try to parse JSON risk data
                            import json
                            project_risks = json.loads(row['project_risks'])
                        except:
                            # If parsing fails, ignore risk data
                            project_risks = []
                    
                    project_data = {
                        'project_name': row.get('project_name', 'Unknown'),
                        'project_type': row.get('project_type', 'Other'),
                        'location': row.get('location', 'Unknown'),
                        'total_budget': row.get('total_budget', 0),
                        'contingency_budget': row.get('contingency_budget', 0),
                        'contingency_used': row.get('contingency_used', 0),
                        'contingency_used_percent': contingency_used_percent,
                        'start_date': datetime.now().date(),
                        'planned_duration': row.get('planned_duration', 12),
                        'actual_duration': row.get('actual_duration', 12),
                        'team_size': row.get('team_size', 10),
                        'project_status': row.get('project_status', 'Completed'),
                        'notes': row.get('notes', ''),
                        'project_risks': project_risks,
                        'created_date': datetime.now()
                    }
                    
                    st.session_state.data_manager.add_project(project_data)
                
                st.success(f"✅ Successfully imported {len(df)} projects!")
                st.rerun()
                
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")

with tab3:
    st.markdown("### Current Project Data")
    
    data = st.session_state.data_manager.get_historical_data()
    
    if len(data) > 0:
        # Project selection for risk management
        st.markdown("#### Risk Register Management")
        project_names = [f"{i}: {row['project_name']}" for i, row in data.iterrows()]
        selected_project = st.selectbox("Select project to manage risks:", project_names)
        
        if selected_project:
            project_index = int(selected_project.split(':')[0])
            project_data = data.iloc[project_index]
            
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**{project_data['project_name']}** - {project_data['project_type']}")
            with col2:
                if st.button("➕ Add New Risk", key="add_risk_existing"):
                    new_risk = {
                        'risk_description': 'New risk - please update description',
                        'risk_owner': '',
                        'risk_category': 'Technical',
                        'cost_exposure': 0,
                        'schedule_exposure': 0,
                        'probability_score': 3,
                        'impact_score': 3,
                        'mitigation_actions': '',
                        'risk_status': 'Open'
                    }
                    st.session_state.data_manager.add_risk_to_project(project_index, new_risk)
                    st.success("Risk added! Refresh to see changes.")
                    st.rerun()
            
            # Display existing risks
            project_risks = project_data.get('project_risks', [])
            if isinstance(project_risks, list) and len(project_risks) > 0:
                st.markdown(f"**Risk Register ({len(project_risks)} risks)**")
                
                for risk_idx, risk in enumerate(project_risks):
                    risk_score = risk.get('probability_score', 3) * risk.get('impact_score', 3)
                    risk_level = "High" if risk_score >= 20 else "Medium" if risk_score >= 10 else "Low"
                    
                    with st.expander(f"🔴 {risk.get('risk_id', f'R{risk_idx+1:03d}')} - {risk.get('risk_description', 'No description')[:60]}... [{risk_level} Risk]"):
                        col1, col2, col3 = st.columns([2, 2, 1])
                        
                        with col1:
                            st.write(f"**Owner:** {risk.get('risk_owner', 'Not assigned')}")
                            st.write(f"**Category:** {risk.get('risk_category', 'Other')}")
                            st.write(f"**Status:** {risk.get('risk_status', 'Open')}")
                            
                        with col2:
                            st.metric("Cost Exposure", f"${risk.get('cost_exposure', 0):,.0f}")
                            st.metric("Schedule Impact", f"{risk.get('schedule_exposure', 0)} days")
                            
                        with col3:
                            st.metric("Risk Score", f"{risk_score}/25")
                            st.write(f"P:{risk.get('probability_score', 3)} × I:{risk.get('impact_score', 3)}")
                        
                        if risk.get('mitigation_actions'):
                            st.write(f"**Mitigation:** {risk.get('mitigation_actions')}")
                        
                        if st.button(f"🗑️ Remove Risk", key=f"remove_existing_risk_{project_index}_{risk_idx}"):
                            st.session_state.data_manager.delete_risk_from_project(project_index, risk_idx)
                            st.success("Risk removed!")
                            st.rerun()
            else:
                st.info("No risks defined for this project. Add risks using the button above.")
        
        st.markdown("---")
        
        # Display current data summary
        display_columns = ['project_name', 'project_type', 'total_budget', 'contingency_budget', 'contingency_used_percent', 'project_status']
        display_data = data[display_columns].copy()
        
        # Add risk summary column
        display_data['risk_count'] = data.apply(lambda row: len(row.get('project_risks', [])), axis=1)
        display_data['total_cost_exposure'] = data.apply(lambda row: sum(risk.get('cost_exposure', 0) for risk in row.get('project_risks', [])), axis=1)
        
        st.markdown("#### Project Portfolio Summary")
        st.dataframe(display_data, use_container_width=True)
        
        # Data summary
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Projects", len(data))
        with col2:
            avg_contingency = data['contingency_used_percent'].mean()
            st.metric("Avg Contingency Used", f"{avg_contingency:.1f}%")
        with col3:
            completed_projects = len(data[data['project_status'] == 'Completed'])
            st.metric("Completed Projects", completed_projects)
        with col4:
            total_budget = data['total_budget'].sum()
            st.metric("Total Portfolio Value", f"${total_budget:,.0f}")
        
        # Export functionality
        st.markdown("### Export Data")
        csv = data.to_csv(index=False)
        st.download_button(
            label="📥 Download as CSV",
            data=csv,
            file_name=f"construction_projects_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
        
        # Clear data option
        st.markdown("---")
        st.warning("⚠️ Danger Zone")
        if st.button("🗑️ Clear All Data", type="secondary"):
            if st.session_state.get('confirm_clear', False):
                st.session_state.data_manager.clear_data()
                st.session_state.confirm_clear = False
                st.success("✅ All data cleared!")
                st.rerun()
            else:
                st.session_state.confirm_clear = True
                st.error("Click again to confirm data deletion!")
    else:
        st.info("📝 No project data available. Add some projects using the forms above.")

# Navigation
st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("🏠 Back to Home"):
        st.switch_page("app.py")
with col2:
    if st.button("📈 View Analysis"):
        st.switch_page("pages/2_Historical_Analysis.py")
